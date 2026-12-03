from __future__ import annotations

import pytest

from noah_code.model_catalog import (
    DEFAULT_LOCAL_CONTEXT_WINDOW,
    ModelCapabilities,
    clear_runtime_model_capabilities,
    curated_catalog_overlay,
    known_context_window,
    register_runtime_model_capabilities,
    resolve_model_capabilities,
)


@pytest.fixture(autouse=True)
def _reset_runtime_caps() -> None:
    clear_runtime_model_capabilities()


def test_responses_only_models_preserve_responses_client_type() -> None:
    overlay = curated_catalog_overlay()
    for route in (
        "openai/gpt-5.3-codex",
        "openai/gpt-5.2-codex",
        "openai/gpt-5.1-codex-max",
        "openai/gpt-5-codex",
        "openai/codex-mini-latest",
        "openai/o3-pro",
    ):
        assert overlay[route]["mode"] == "responses"
        caps = resolve_model_capabilities(route)
        assert isinstance(caps, ModelCapabilities)
        assert caps.client_type == "responses"
        assert caps.nooa_client_type == "responses"
        assert caps.supports_stream_options is False
        assert caps.supports_reasoning is True

    # Bare OpenAI IDs and Azure deployments also resolve to responses.
    assert resolve_model_capabilities("gpt-5.3-codex").client_type == "responses"
    assert resolve_model_capabilities("o3-pro").client_type == "responses"
    assert resolve_model_capabilities("azure/gpt-5.3-codex").client_type == "responses"

    # OpenRouter serves Codex models over Chat Completions.
    or_caps = resolve_model_capabilities("openrouter/openai/gpt-5.3-codex")
    assert or_caps.client_type == "chat"
    assert or_caps.nooa_client_type == "completion"
    assert or_caps.supports_stream_options is True
    assert overlay["openrouter/openai/gpt-5.3-codex"]["mode"] == "chat"


def test_claude_sonnet_4_6_context_window_is_one_million() -> None:
    assert known_context_window("anthropic/claude-sonnet-4-6") == 1_000_000
    assert known_context_window("claude-sonnet-4-6") == 1_000_000
    assert known_context_window("openrouter/anthropic/claude-sonnet-4.6") == 1_000_000

    caps = resolve_model_capabilities("anthropic/claude-sonnet-4-6")
    assert caps.context_window == 1_000_000
    assert caps.max_output_tokens == 128_000
    assert caps.client_type == "chat"
    assert caps.supports_reasoning is True
    assert caps.supported_reasoning_efforts == ("low", "medium", "high")
    assert caps.min_reasoning_max_tokens == 16_384
    assert caps.prompt_cache_strategy == "anthropic"
    assert caps.model_tier == "frontier"
    assert "image" in caps.media_inputs


def test_unknown_local_models_get_conservative_context_fallback_and_runtime_override() -> None:
    caps = resolve_model_capabilities("ollama/qwen2.5-coder:7b")
    assert caps.context_window == DEFAULT_LOCAL_CONTEXT_WINDOW == 32_768
    assert caps.model_tier == "local"
    assert caps.supports_stream_options is False
    assert caps.supported_reasoning_efforts == ()
    assert caps.prompt_cache_strategy == "none"

    # Local Ollama model sharing a cloud name must not borrow cloud context windows.
    local_r1 = resolve_model_capabilities("ollama/deepseek-r1")
    assert local_r1.context_window == 32_768
    assert local_r1.supports_reasoning is True
    assert local_r1.supported_reasoning_efforts == ()

    # Explicit runtime_context_window takes top precedence.
    explicit = resolve_model_capabilities("ollama/qwen2.5-coder:7b", runtime_context_window=65_536)
    assert explicit.context_window == 65_536

    # Live-discovered runtime metadata (e.g. Ollama /api/show) updates capabilities.
    register_runtime_model_capabilities(
        "ollama/qwen3-vl:8b",
        context_window=131_072,
        supports_function_calling=True,
        supports_reasoning=True,
        media_inputs=("image",),
    )
    discovered = resolve_model_capabilities("ollama/qwen3-vl:8b")
    assert discovered.context_window == 131_072
    assert discovered.supports_function_calling is True
    assert discovered.supports_reasoning is True
    assert discovered.media_inputs == ("image",)


def test_provider_tiers_reasoning_and_function_calling_profiles() -> None:
    gemini_pro = resolve_model_capabilities("gemini/gemini-2.5-pro")
    assert gemini_pro.model_tier == "frontier"
    assert gemini_pro.context_window == 1_048_576
    assert gemini_pro.supported_reasoning_efforts == ("low", "medium", "high")
    assert gemini_pro.prompt_cache_strategy == "gemini"

    gemini_flash = resolve_model_capabilities("gemini/gemini-2.5-flash")
    assert gemini_flash.model_tier == "small"
    assert "none" in gemini_flash.supported_reasoning_efforts

    gpt4o_mini = resolve_model_capabilities("openai/gpt-4o-mini")
    assert gpt4o_mini.model_tier == "small"
    assert gpt4o_mini.supports_reasoning is False
    assert gpt4o_mini.supported_reasoning_efforts == ()

    ds_reasoner = resolve_model_capabilities("deepseek/deepseek-reasoner")
    assert ds_reasoner.supports_reasoning is True
    assert ds_reasoner.supported_reasoning_efforts == ()
    assert ds_reasoner.supports_function_calling is False
    assert ds_reasoner.prompt_cache_strategy == "deepseek"

    codex_caps = resolve_model_capabilities("codex/gpt-5.3-codex")
    assert codex_caps.context_window == 272_000
    assert codex_caps.supports_reasoning is True
    assert "xhigh" in codex_caps.supported_reasoning_efforts
    assert codex_caps.min_reasoning_max_tokens is None
