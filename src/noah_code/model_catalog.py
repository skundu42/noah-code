"""Curated catalog of mainstream coding models (2025-2026) and OpenRouter routes.

Supplements LiteLLM's static backup JSON so users can pick any recent coding
model or any OpenAI / Anthropic model on OpenRouter directly from the TUI
picker without typing raw model identifiers, even offline or before API-key
entry.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

ClientType = Literal["chat", "responses"]
ModelTier = Literal["frontier", "standard", "small", "local"]

DEFAULT_LOCAL_CONTEXT_WINDOW = 32_768
DEFAULT_MIN_REASONING_MAX_TOKENS = 16_384

_LOCAL_PROVIDERS = frozenset({"ollama", "lmstudio", "vllm", "llamacpp"})
_NO_STREAM_OPTIONS_PROVIDERS = frozenset(
    {"ollama", "lmstudio", "vllm", "llamacpp", "custom", "codex", "perplexity"}
)


@dataclass(frozen=True)
class ModelCapabilities:
    """Structured runtime capability descriptor for any cloud or local model."""

    client_type: ClientType = "chat"
    context_window: int | None = None
    max_output_tokens: int | None = None
    supports_reasoning: bool = False
    supports_sampling: bool = True
    supported_reasoning_efforts: tuple[str, ...] = ()
    supports_function_calling: bool = True
    supports_stream_options: bool = True
    min_reasoning_max_tokens: int | None = None
    media_inputs: tuple[str, ...] = ()
    model_tier: ModelTier = "standard"
    prompt_cache_strategy: str = "auto"

    @property
    def nooa_client_type(self) -> Literal["completion", "responses"]:
        """Return NOOA's client_type name corresponding to this model's transport."""
        return "responses" if self.client_type == "responses" else "completion"


@dataclass(frozen=True)
class CuratedModelSpec:
    """Metadata for a first-class selectable model route."""

    provider: str  # Noah provider key (e.g. "openrouter", "openai", "anthropic")
    model_id: str  # Provider-relative ID shown in picker (e.g. "anthropic/claude-sonnet-5.5")
    context_tokens: int
    tag: str  # Short capability label shown in the picker description
    rank: int  # Lower sorts higher in the picker; < 100 = featured coding tier
    quick_pick: bool = False  # Included in cross-provider "Popular coding models" picker
    mode: ClientType = "chat"  # "responses" for Responses-API-only routes


def _entry(
    litellm_provider: str,
    context_tokens: int,
    tag: str,
    rank: int,
    *,
    mode: ClientType = "chat",
) -> dict[str, Any]:
    return {
        "litellm_provider": litellm_provider,
        "mode": mode,
        "max_input_tokens": context_tokens,
        "supports_function_calling": True,
        "_curated_tag": tag,
        "_curated_rank": rank,
    }


# ---------------------------------------------------------------------------
# 1. OpenRouter: Routers + ALL Anthropic + ALL OpenAI + Last-12-Months Coding
# ---------------------------------------------------------------------------

_OPENROUTER_SPECS: tuple[tuple[str, int, str, int, bool], ...] = (
    # Featured Coding & Agentic Flagships (Last 12 Months) — Ranks 1..65
    ("openrouter/auto-code", 2_000_000, "★ Coding router · auto-selects top coding model", 1, True),
    ("anthropic/claude-sonnet-5.5", 1_000_000, "★ Coding flagship · Anthropic Claude Sonnet 5.5", 2, True),
    ("anthropic/claude-opus-5.5", 1_000_000, "★ Coding & architecture · Anthropic Claude Opus 5.5", 3, True),
    ("openai/gpt-5.3-codex", 400_000, "★ Agentic coding · OpenAI GPT-5.3 Codex", 4, True),
    ("openai/gpt-6.3-astra", 1_050_000, "★ Complex coding · OpenAI GPT-6.3 Astra", 5, True),
    ("openai/gpt-6.2-sol", 1_050_000, "★ Everyday coding · OpenAI GPT-6.2 Sol", 6, True),
    ("google/gemini-4-neon", 1_048_576, "★ Fast coding · Google Gemini 4 Neon", 7, True),
    ("openai/gpt-6.2-astra", 1_050_000, "OpenAI GPT-6.2 Astra", 38, False),
    ("openai/gpt-6.2-astra-pro", 1_050_000, "OpenAI GPT-6.2 Astra Pro", 39, False),
    ("openai/gpt-6.2-sol-pro", 1_050_000, "OpenAI GPT-6.2 Sol Pro", 40, False),
    ("openai/gpt-6.1-terra-pro", 1_050_000, "★ Frontier reasoning & code · OpenAI GPT-6.1 Terra Pro", 41, False),
    ("openai/gpt-6.1-terra", 1_050_000, "★ Frontier coding · OpenAI GPT-6.1 Terra", 42, True),
    ("anthropic/claude-sonnet-5", 200_000, "★ Coding workhorse · Anthropic Claude Sonnet 5", 43, False),
    ("anthropic/claude-opus-5", 200_000, "★ Deep reasoning & code · Anthropic Claude Opus 5", 8, True),
    ("anthropic/claude-sonnet-4.6", 1_000_000, "★ Coding workhorse · Anthropic Claude Sonnet 4.6", 9, True),
    ("anthropic/claude-opus-4.8", 200_000, "★ Deep refactoring · Anthropic Claude Opus 4.8", 10, True),
    ("openai/gpt-5.5", 1_050_000, "★ Frontier coding · OpenAI GPT-5.5", 11, True),
    ("openai/gpt-5.4", 1_050_000, "★ Coding & tool use · OpenAI GPT-5.4", 12, True),
    ("openai/gpt-5.2-codex", 400_000, "★ Agentic coding · OpenAI GPT-5.2 Codex", 13, True),
    ("openai/gpt-5.1-codex-max", 400_000, "★ Long-horizon coding · OpenAI GPT-5.1 Codex Max", 14, True),
    ("qwen/qwen3-coder-next", 262_144, "★ Open-weight coding · Qwen3 Coder Next", 15, True),
    ("qwen/qwen4-max", 1_000_000, "★ Frontier coding · Alibaba Qwen4 Max", 16, True),
    ("deepseek/deepseek-v4.1-flash", 1_048_576, "★ Fast high-value coding · DeepSeek V4.1 Flash", 17, True),
    ("deepseek/deepseek-v4-pro", 1_048_576, "★ Frontier reasoning & code · DeepSeek V4 Pro", 18, True),
    ("google/gemini-4-hydrogen", 1_048_576, "★ 1M-ctx coding · Google Gemini 4 Hydrogen", 19, True),
    ("google/gemini-3.8-flash", 1_048_576, "★ Fast 1M-ctx coding · Google Gemini 3.8 Flash", 20, True),
    ("google/gemini-3.1-pro-preview", 1_048_576, "★ 1M-ctx architecture · Google Gemini 3.1 Pro", 21, True),
    ("x-ai/grok-build-0.1", 256_000, "★ Agentic engineering · xAI Grok Build 0.1", 22, True),
    ("x-ai/grok-4.7", 500_000, "★ Frontier coding · xAI Grok 4.7", 23, True),
    ("x-ai/grok-code-fast-1", 256_000, "★ Low-latency coding · xAI Grok Code Fast 1", 24, True),
    ("mistralai/devstral-2512", 262_144, "★ SWE agent model · Mistral Devstral 2512", 25, True),
    ("mistralai/codestral-2508", 256_000, "★ Code generation · Mistral Codestral 2508", 26, True),
    ("mistralai/mistral-large-4-0", 1_048_576, "★ Frontier 1M-ctx · Mistral Large 4.0", 27, True),
    ("moonshotai/kimi-k2.7-code", 262_144, "★ Specialized coding · Moonshot Kimi K2.7 Code", 28, True),
    ("moonshotai/kimi-k3.1-pro", 1_048_576, "★ 1M-ctx agentic coding · Moonshot Kimi K3.1 Pro", 29, True),
    ("z-ai/glm-5.3-prime", 1_000_000, "★ Long-horizon coding · Z.ai GLM-5.3 Prime", 30, True),
    ("z-ai/glm-5.3", 1_048_576, "★ Agentic coding · Z.ai GLM-5.3", 31, True),
    ("z-ai/glm-5.2", 1_048_576, "★ SWE-bench coding · Z.ai GLM-5.2", 32, True),
    ("minimax/minimax-m3.1-flash", 1_048_576, "★ Fast 1M-ctx coding · MiniMax M3.1 Flash", 33, True),
    ("minimax/minimax-m3", 1_048_576, "★ Agentic coding · MiniMax M3", 34, True),
    ("openrouter/pareto-code", 2_000_000, "★ Cost/quality Pareto coding router", 35, False),
    ("openrouter/auto", 2_000_000, "OpenRouter dynamic model router", 36, False),
    ("openrouter/free", 200_000, "OpenRouter free-tier model router", 37, False),
    # Complete Anthropic Lineup on OpenRouter — Ranks 70..95
    ("anthropic/claude-haiku-5.5", 1_000_000, "Anthropic Claude Haiku 5.5 · fast coding", 70, False),
    ("anthropic/claude-fable-5.2", 1_000_000, "Anthropic Claude Fable 5.2", 71, True),
    ("anthropic/claude-fable-5.1", 200_000, "Anthropic Claude Fable 5.1", 72, False),
    ("anthropic/claude-fable-5", 200_000, "Anthropic Claude Fable 5", 73, False),
    ("anthropic/claude-opus-4.7", 200_000, "Anthropic Claude Opus 4.7", 74, False),
    ("anthropic/claude-opus-4.6", 1_000_000, "Anthropic Claude Opus 4.6", 75, False),
    ("anthropic/claude-opus-4.5", 200_000, "Anthropic Claude Opus 4.5", 76, False),
    ("anthropic/claude-opus-4.1", 200_000, "Anthropic Claude Opus 4.1", 77, False),
    ("anthropic/claude-opus-4", 200_000, "Anthropic Claude Opus 4", 78, False),
    ("anthropic/claude-sonnet-4.5", 200_000, "Anthropic Claude Sonnet 4.5", 79, False),
    ("anthropic/claude-sonnet-4", 200_000, "Anthropic Claude Sonnet 4", 80, False),
    ("anthropic/claude-haiku-4.5", 200_000, "Anthropic Claude Haiku 4.5 · fast & compact", 81, False),
    ("anthropic/claude-3.7-sonnet", 200_000, "Anthropic Claude 3.7 Sonnet", 82, False),
    ("anthropic/claude-3.7-sonnet:thinking", 200_000, "Anthropic Claude 3.7 Sonnet (thinking)", 83, False),
    ("anthropic/claude-3.5-sonnet", 200_000, "Anthropic Claude 3.5 Sonnet", 84, False),
    ("anthropic/claude-3.5-haiku", 200_000, "Anthropic Claude 3.5 Haiku", 85, False),
    ("anthropic/claude-3-opus", 200_000, "Anthropic Claude 3 Opus", 86, False),
    ("anthropic/claude-3-haiku", 200_000, "Anthropic Claude 3 Haiku", 87, False),
    # Complete OpenAI Lineup on OpenRouter — Ranks 100..155
    ("openai/gpt-6.1-sol-pro", 1_050_000, "OpenAI GPT-6.1 Sol Pro", 100, False),
    ("openai/gpt-6.1-sol", 1_050_000, "OpenAI GPT-6.1 Sol", 101, False),
    ("openai/gpt-6-astra-pro", 1_050_000, "OpenAI GPT-6 Astra Pro", 102, False),
    ("openai/gpt-6-astra", 1_050_000, "OpenAI GPT-6 Astra", 103, False),
    ("openai/gpt-6-sol-pro", 1_050_000, "OpenAI GPT-6 Sol Pro", 104, False),
    ("openai/gpt-6-sol", 1_050_000, "OpenAI GPT-6 Sol", 105, False),
    ("openai/gpt-6-luna-pro", 1_050_000, "OpenAI GPT-6 Luna Pro", 106, False),
    ("openai/gpt-6-luna", 1_050_000, "OpenAI GPT-6 Luna", 107, False),
    ("openai/gpt-5.6-terra-pro", 1_050_000, "OpenAI GPT-5.6 Terra Pro", 108, False),
    ("openai/gpt-5.6-terra", 1_050_000, "OpenAI GPT-5.6 Terra", 109, False),
    ("openai/gpt-5.6-sol-pro", 1_050_000, "OpenAI GPT-5.6 Sol Pro", 110, False),
    ("openai/gpt-5.6-sol", 1_050_000, "OpenAI GPT-5.6 Sol", 111, False),
    ("openai/gpt-5.6-luna-pro", 1_050_000, "OpenAI GPT-5.6 Luna Pro", 112, False),
    ("openai/gpt-5.6-luna", 1_050_000, "OpenAI GPT-5.6 Luna", 113, False),
    ("openai/gpt-5.5-pro", 1_050_000, "OpenAI GPT-5.5 Pro", 114, False),
    ("openai/gpt-5.4-pro", 1_050_000, "OpenAI GPT-5.4 Pro", 115, False),
    ("openai/gpt-5.4-mini", 400_000, "OpenAI GPT-5.4 Mini · fast coding", 116, False),
    ("openai/gpt-5.4-nano", 400_000, "OpenAI GPT-5.4 Nano · lightweight", 117, False),
    ("openai/gpt-5.2-pro", 400_000, "OpenAI GPT-5.2 Pro", 118, False),
    ("openai/gpt-5.2", 400_000, "OpenAI GPT-5.2", 119, False),
    ("openai/gpt-5.2-chat", 400_000, "OpenAI GPT-5.2 Chat", 120, False),
    ("openai/gpt-5.1-codex", 400_000, "OpenAI GPT-5.1 Codex", 121, False),
    ("openai/gpt-5.1-codex-mini", 400_000, "OpenAI GPT-5.1 Codex Mini", 122, False),
    ("openai/gpt-5.1", 400_000, "OpenAI GPT-5.1", 123, False),
    ("openai/gpt-5-codex", 400_000, "OpenAI GPT-5 Codex", 124, False),
    ("openai/gpt-5-pro", 400_000, "OpenAI GPT-5 Pro", 125, False),
    ("openai/gpt-5", 400_000, "OpenAI GPT-5", 126, False),
    ("openai/gpt-5-mini", 400_000, "OpenAI GPT-5 Mini", 127, False),
    ("openai/gpt-5-nano", 400_000, "OpenAI GPT-5 Nano", 128, False),
    ("openai/gpt-5-chat", 400_000, "OpenAI GPT-5 Chat", 129, False),
    ("openai/o4-mini", 200_000, "OpenAI o4-mini reasoning", 130, False),
    ("openai/o4-mini-high", 200_000, "OpenAI o4-mini (high reasoning)", 131, False),
    ("openai/o3-pro", 200_000, "OpenAI o3-pro reasoning", 132, False),
    ("openai/o3", 200_000, "OpenAI o3 reasoning", 133, False),
    ("openai/o3-mini-high", 200_000, "OpenAI o3-mini (high reasoning)", 134, False),
    ("openai/o3-mini", 200_000, "OpenAI o3-mini reasoning", 135, False),
    ("openai/o1", 200_000, "OpenAI o1 reasoning", 136, False),
    ("openai/gpt-4.1", 1_047_576, "OpenAI GPT-4.1 · 1M context", 137, False),
    ("openai/gpt-4.1-mini", 1_047_576, "OpenAI GPT-4.1 Mini · 1M context", 138, False),
    ("openai/gpt-4.1-nano", 1_047_576, "OpenAI GPT-4.1 Nano · 1M context", 139, False),
    ("openai/gpt-4o", 128_000, "OpenAI GPT-4o", 140, False),
    ("openai/gpt-4o-2024-11-20", 128_000, "OpenAI GPT-4o (2024-11-20)", 141, False),
    ("openai/gpt-4o-2024-08-06", 128_000, "OpenAI GPT-4o (2024-08-06)", 142, False),
    ("openai/gpt-4o-2024-05-13", 128_000, "OpenAI GPT-4o (2024-05-13)", 143, False),
    ("openai/gpt-4o-mini", 128_000, "OpenAI GPT-4o Mini", 144, False),
    ("openai/gpt-4o-mini-2024-07-18", 128_000, "OpenAI GPT-4o Mini (2024-07-18)", 145, False),
    ("openai/gpt-chat-latest", 128_000, "OpenAI ChatGPT latest", 146, False),
    ("openai/gpt-oss-120b", 131_072, "OpenAI gpt-oss-120b open-weight", 147, False),
    ("openai/gpt-oss-20b", 131_072, "OpenAI gpt-oss-20b open-weight", 148, False),
    ("openai/gpt-4", 8_192, "OpenAI GPT-4", 149, False),
    ("openai/gpt-3.5-turbo", 16_385, "OpenAI GPT-3.5 Turbo", 150, False),
    # Additional Mainstream Coding Models Released in Last 12 Months on OpenRouter — Ranks 160..240
    ("qwen/qwen3-coder-flash", 1_000_000, "Qwen3 Coder Flash · 1M-ctx fast coding", 160, False),
    ("qwen/qwen3-coder", 262_144, "Qwen3 Coder 480B A35B · coding specialist", 161, False),
    ("qwen/qwen3-coder-30b-a3b-instruct", 262_144, "Qwen3 Coder 30B A3B · fast MoE coding", 162, False),
    ("qwen/qwen3.8-max-prime", 1_000_000, "Qwen3.8 Max Prime · 1M context", 163, False),
    ("qwen/qwen3.8-max-0902", 1_000_000, "Qwen3.8 Max (0902) · 1M context", 164, False),
    ("qwen/qwen3.8-2.4t-a95b", 1_048_576, "Qwen3.8 2.4T A95B MoE", 165, False),
    ("qwen/qwen3.8-flash", 1_000_000, "Qwen3.8 Flash · 1M context", 166, False),
    ("qwen/qwen3.8-27b", 1_024_000, "Qwen3.8 27B · 1M context", 167, False),
    ("qwen/qwen3.7-max", 1_000_000, "Qwen3.7 Max · 1M context", 168, False),
    ("qwen/qwen3.7-plus", 1_000_000, "Qwen3.7 Plus · 1M context", 169, False),
    ("qwen/qwen3.7-flash", 1_000_000, "Qwen3.7 Flash · 1M context", 170, False),
    ("qwen/qwen3.6-plus", 1_000_000, "Qwen3.6 Plus · 1M context", 171, False),
    ("qwen/qwen3.6-flash", 1_000_000, "Qwen3.6 Flash · 1M context", 172, False),
    ("qwen/qwen3.6-35b-a3b", 262_144, "Qwen3.6 35B A3B MoE", 173, False),
    ("qwen/qwen3.6-27b", 262_144, "Qwen3.6 27B", 174, False),
    ("qwen/qwen3.5-plus-20260420", 1_000_000, "Qwen3.5 Plus · 1M context", 175, False),
    ("qwen/qwen3.5-397b-a17b", 262_144, "Qwen3.5 397B A17B MoE", 176, False),
    ("qwen/qwen3.5-122b-a10b", 262_144, "Qwen3.5 122B A10B MoE", 177, False),
    ("deepseek/deepseek-v4.1-flash-1017", 1_048_576, "DeepSeek V4.1 Flash (1017)", 178, False),
    ("deepseek/deepseek-v4-pro-0813", 1_048_576, "DeepSeek V4 Pro (0813)", 179, False),
    ("deepseek/deepseek-v4-flash", 1_048_576, "DeepSeek V4 Flash · 1M context", 180, False),
    ("deepseek/deepseek-v4-flash-0731", 1_048_576, "DeepSeek V4 Flash (0731)", 181, False),
    ("deepseek/deepseek-v3.2", 163_840, "DeepSeek V3.2 · coding & reasoning", 182, False),
    ("deepseek/deepseek-r1-0528", 163_840, "DeepSeek R1 (0528) reasoning", 183, False),
    ("deepseek/deepseek-r1", 163_840, "DeepSeek R1 reasoning", 184, False),
    ("deepseek/deepseek-chat-v3-0324", 163_840, "DeepSeek V3 (0324)", 185, False),
    ("google/gemini-4-carbon", 1_048_576, "Google Gemini 4 Carbon · 1M context", 186, True),
    ("google/gemini-4-argon", 1_048_576, "Google Gemini 4 Argon · 1M context", 187, False),
    ("google/gemini-3.7-flash", 1_048_576, "Google Gemini 3.7 Flash · 1M context", 188, False),
    ("google/gemini-3.6-flash", 1_048_576, "Google Gemini 3.6 Flash · 1M context", 189, False),
    ("google/gemini-3.5-flash", 1_048_576, "Google Gemini 3.5 Flash · 1M context", 190, False),
    ("google/gemini-3.5-flash-lite", 1_048_576, "Google Gemini 3.5 Flash Lite", 191, False),
    ("google/gemini-3.1-pro-preview-customtools", 1_048_576, "Google Gemini 3.1 Pro (custom tools)", 192, False),
    ("google/gemini-3.1-flash-lite", 1_048_576, "Google Gemini 3.1 Flash Lite", 193, False),
    ("google/gemini-3-flash-preview", 1_048_576, "Google Gemini 3 Flash", 194, False),
    ("google/gemini-2.5-pro", 1_048_576, "Google Gemini 2.5 Pro · 1M context", 195, False),
    ("google/gemini-2.5-flash", 1_048_576, "Google Gemini 2.5 Flash · 1M context", 196, False),
    ("google/gemma-4-31b-it", 262_144, "Google Gemma 4 31B Instruct", 197, False),
    ("google/gemma-4-26b-a4b-it", 262_144, "Google Gemma 4 26B A4B MoE", 198, False),
    ("x-ai/grok-4.6", 500_000, "xAI Grok 4.6 · 500k context", 199, False),
    ("x-ai/grok-4.5", 500_000, "xAI Grok 4.5 · 500k context", 200, False),
    ("x-ai/grok-4.3", 1_000_000, "xAI Grok 4.3 · 1M context", 201, False),
    ("x-ai/grok-4.20", 2_000_000, "xAI Grok 4.20 · 2M context", 202, False),
    ("x-ai/grok-4", 256_000, "xAI Grok 4", 203, False),
    ("mistralai/mistral-medium-3-5", 262_144, "Mistral Medium 3.5", 204, False),
    ("mistralai/mistral-small-2603", 262_144, "Mistral Small (2603)", 205, False),
    ("mistralai/ministral-14b-2512", 262_144, "Mistral Ministral 14B (2512)", 206, False),
    ("moonshotai/kimi-k3", 1_048_576, "Moonshot Kimi K3 · 1M context", 207, False),
    ("moonshotai/kimi-k2.6", 262_144, "Moonshot Kimi K2.6 · coding & agents", 208, False),
    ("moonshotai/kimi-k2.5", 262_144, "Moonshot Kimi K2.5 · coding & vision", 209, False),
    ("z-ai/glm-5.3-flashx", 1_048_576, "Z.ai GLM-5.3 FlashX · fast 1M context", 210, False),
    ("z-ai/glm-5.3-flash", 1_048_576, "Z.ai GLM-5.3 Flash · 1M context", 211, False),
    ("z-ai/glm-5.1", 204_800, "Z.ai GLM-5.1 · agentic coding", 212, False),
    ("z-ai/glm-5", 204_800, "Z.ai GLM-5 · agentic coding", 213, False),
    ("z-ai/glm-5-turbo", 202_752, "Z.ai GLM-5 Turbo", 214, False),
    ("z-ai/glm-4.7", 204_800, "Z.ai GLM-4.7 · coding", 215, False),
    ("z-ai/glm-4.7-flash", 200_000, "Z.ai GLM-4.7 Flash", 216, False),
    ("minimax/minimax-m2.7", 196_608, "MiniMax M2.7 · SWE coding", 217, False),
    ("minimax/minimax-m2.5", 198_000, "MiniMax M2.5 · SWE coding", 218, False),
    ("cohere/north-mini-code:free", 256_000, "Cohere North Mini Code (free tier)", 219, False),
    ("cohere/command-a-plus", 192_000, "Cohere Command A Plus", 220, False),
    ("meta-llama/llama-4-maverick", 1_048_576, "Meta Llama 4 Maverick", 221, False),
    ("meta-llama/llama-4-scout", 1_048_576, "Meta Llama 4 Scout", 222, False),
)


# ---------------------------------------------------------------------------
# 2. Direct Provider Curated Lineups (Last 12 Months Coding + Flagship Models)
# ---------------------------------------------------------------------------

_DIRECT_PROVIDER_SPECS: tuple[CuratedModelSpec, ...] = (
    # Anthropic Direct
    CuratedModelSpec("anthropic", "claude-sonnet-5-5", 1_000_000, "★ Coding flagship · Claude Sonnet 5.5", 1, True),
    CuratedModelSpec("anthropic", "claude-opus-5-5", 1_000_000, "★ Architecture & deep code · Claude Opus 5.5", 2, True),
    CuratedModelSpec("anthropic", "claude-sonnet-5", 200_000, "★ Coding workhorse · Claude Sonnet 5", 3, True),
    CuratedModelSpec("anthropic", "claude-opus-5", 200_000, "★ Frontier reasoning · Claude Opus 5", 4, True),
    CuratedModelSpec("anthropic", "claude-haiku-5-5", 1_000_000, "★ Fast coding · Claude Haiku 5.5", 5, False),
    CuratedModelSpec("anthropic", "claude-sonnet-4-6", 1_000_000, "★ Coding workhorse · Claude Sonnet 4.6", 6, True),
    CuratedModelSpec("anthropic", "claude-opus-4-8", 200_000, "★ Deep refactoring · Claude Opus 4.8", 7, False),
    CuratedModelSpec("anthropic", "claude-opus-4-7", 200_000, "Claude Opus 4.7", 8, False),
    CuratedModelSpec("anthropic", "claude-opus-4-6", 1_000_000, "Claude Opus 4.6", 9, False),
    CuratedModelSpec("anthropic", "claude-sonnet-4-5", 200_000, "Claude Sonnet 4.5", 10, False),
    CuratedModelSpec("anthropic", "claude-opus-4-5", 200_000, "Claude Opus 4.5", 11, False),
    CuratedModelSpec("anthropic", "claude-haiku-4-5", 200_000, "Claude Haiku 4.5 · fast & compact", 12, False),
    CuratedModelSpec("anthropic", "claude-fable-5-2", 1_000_000, "Claude Fable 5.2", 13, True),
    CuratedModelSpec("anthropic", "claude-fable-5-1", 200_000, "Claude Fable 5.1", 14, False),
    CuratedModelSpec("anthropic", "claude-fable-5", 200_000, "Claude Fable 5", 15, False),
    # OpenAI Direct
    CuratedModelSpec("openai", "gpt-5.3-codex", 400_000, "★ Agentic coding · GPT-5.3 Codex", 1, True, mode="responses"),
    CuratedModelSpec("openai", "gpt-6.3-astra", 922_000, "★ Complex coding & visual design · GPT-6.3 Astra", 2, True, mode="responses"),
    CuratedModelSpec("openai", "gpt-6.2-sol", 922_000, "★ Everyday coding · GPT-6.2 Sol", 3, True, mode="responses"),
    CuratedModelSpec("openai", "gpt-6.2-astra", 922_000, "GPT-6.2 Astra", 4, False, mode="responses"),
    CuratedModelSpec("openai", "gpt-6.1-terra-pro", 1_050_000, "★ Frontier reasoning & code · GPT-6.1 Terra Pro", 5, True),
    CuratedModelSpec("openai", "gpt-6.1-terra", 1_050_000, "★ Frontier coding · GPT-6.1 Terra", 6, True),
    CuratedModelSpec("openai", "gpt-6.1-sol", 1_050_000, "★ Fast frontier coding · GPT-6.1 Sol", 7, False),
    CuratedModelSpec("openai", "gpt-6-astra", 1_050_000, "GPT-6 Astra · 1M context", 8, False),
    CuratedModelSpec("openai", "gpt-6-sol", 1_050_000, "GPT-6 Sol · 1M context", 9, False),
    CuratedModelSpec("openai", "gpt-6-luna", 1_050_000, "GPT-6 Luna · 1M context", 10, False),
    CuratedModelSpec("openai", "gpt-5.6-terra", 1_050_000, "GPT-5.6 Terra", 11, False),
    CuratedModelSpec("openai", "gpt-5.6-sol", 1_050_000, "GPT-5.6 Sol", 12, False),
    CuratedModelSpec("openai", "gpt-5.5", 1_050_000, "★ Frontier coding · GPT-5.5", 13, True),
    CuratedModelSpec("openai", "gpt-5.5-pro", 1_050_000, "GPT-5.5 Pro", 14, False, mode="responses"),
    CuratedModelSpec("openai", "gpt-5.4", 1_050_000, "★ Coding & tool use · GPT-5.4", 15, True),
    CuratedModelSpec("openai", "gpt-5.4-pro", 1_050_000, "GPT-5.4 Pro", 16, False, mode="responses"),
    CuratedModelSpec("openai", "gpt-5.4-mini", 400_000, "★ Fast coding · GPT-5.4 Mini", 17, False),
    CuratedModelSpec("openai", "gpt-5.4-nano", 400_000, "GPT-5.4 Nano", 18, False),
    CuratedModelSpec("openai", "gpt-5.2-codex", 400_000, "★ Agentic coding · GPT-5.2 Codex", 19, True, mode="responses"),
    CuratedModelSpec("openai", "gpt-5.2", 400_000, "GPT-5.2", 20, False),
    CuratedModelSpec("openai", "gpt-5.1-codex-max", 400_000, "★ Long-horizon coding · GPT-5.1 Codex Max", 21, False, mode="responses"),
    CuratedModelSpec("openai", "gpt-5.1-codex", 400_000, "GPT-5.1 Codex", 22, False, mode="responses"),
    CuratedModelSpec("openai", "gpt-5.1-codex-mini", 400_000, "GPT-5.1 Codex Mini", 23, False, mode="responses"),
    CuratedModelSpec("openai", "gpt-5-codex", 400_000, "GPT-5 Codex", 24, False, mode="responses"),
    CuratedModelSpec("openai", "gpt-5", 400_000, "GPT-5", 25, False),
    CuratedModelSpec("openai", "gpt-5-mini", 400_000, "GPT-5 Mini", 26, False),
    CuratedModelSpec("openai", "codex-mini-latest", 200_000, "Codex Mini (latest)", 27, False, mode="responses"),
    CuratedModelSpec("openai", "o4-mini", 200_000, "o4-mini reasoning", 28, False),
    CuratedModelSpec("openai", "o3", 200_000, "o3 reasoning", 29, False),
    CuratedModelSpec("openai", "o3-pro", 200_000, "o3-pro reasoning", 30, False, mode="responses"),
    CuratedModelSpec("openai", "gpt-4.1", 1_047_576, "GPT-4.1 · 1M context", 31, False),
    CuratedModelSpec("openai", "gpt-4.1-mini", 1_047_576, "GPT-4.1 Mini · 1M context", 32, False),
    CuratedModelSpec("openai", "gpt-4o", 128_000, "GPT-4o", 33, False),
    CuratedModelSpec("openai", "gpt-4o-mini", 128_000, "GPT-4o Mini", 34, False),
    # Google Gemini Direct
    CuratedModelSpec("gemini", "gemini-4-hydrogen", 1_048_576, "★ 1M-ctx coding · Gemini 4 Hydrogen", 1, True),
    CuratedModelSpec("gemini", "gemini-4-carbon", 1_048_576, "★ 1M-ctx coding · Gemini 4 Carbon", 2, True),
    CuratedModelSpec("gemini", "gemini-4-neon", 1_048_576, "★ Fast coding · Gemini 4 Neon", 3, True),
    CuratedModelSpec("gemini", "gemini-4-argon", 1_048_576, "Gemini 4 Argon · legacy alias for Carbon", 18, False),
    CuratedModelSpec("gemini", "gemini-3.8-flash", 1_048_576, "★ Fast 1M-ctx coding · Gemini 3.8 Flash", 4, True),
    CuratedModelSpec("gemini", "gemini-3.7-flash", 1_048_576, "Gemini 3.7 Flash · 1M context", 5, False),
    CuratedModelSpec("gemini", "gemini-3.6-flash", 1_048_576, "Gemini 3.6 Flash · 1M context", 6, False),
    CuratedModelSpec("gemini", "gemini-3.5-flash", 1_048_576, "Gemini 3.5 Flash · 1M context", 7, False),
    CuratedModelSpec("gemini", "gemini-3.5-flash-lite", 1_048_576, "Gemini 3.5 Flash Lite", 8, False),
    CuratedModelSpec("gemini", "gemini-3.1-pro-preview", 1_048_576, "★ 1M-ctx architecture · Gemini 3.1 Pro", 9, True),
    CuratedModelSpec("gemini", "gemini-3.1-pro-preview-customtools", 1_048_576, "Gemini 3.1 Pro (custom tools)", 10, False),
    CuratedModelSpec("gemini", "gemini-3.1-flash-lite", 1_048_576, "Gemini 3.1 Flash Lite", 11, False),
    CuratedModelSpec("gemini", "gemini-3-pro-preview", 1_048_576, "Gemini 3 Pro Preview", 12, False),
    CuratedModelSpec("gemini", "gemini-3-flash-preview", 1_048_576, "Gemini 3 Flash Preview", 13, False),
    CuratedModelSpec("gemini", "gemini-2.5-pro", 1_048_576, "Gemini 2.5 Pro · 1M context", 14, False),
    CuratedModelSpec("gemini", "gemini-2.5-flash", 1_048_576, "Gemini 2.5 Flash · 1M context", 15, False),
    # DeepSeek Direct
    CuratedModelSpec("deepseek", "deepseek-v4.1-flash", 1_048_576, "★ Fast 1M-ctx coding · DeepSeek V4.1 Flash", 1, True),
    CuratedModelSpec("deepseek", "deepseek-v4-pro", 1_048_576, "★ Frontier reasoning & code · DeepSeek V4 Pro", 2, True),
    CuratedModelSpec("deepseek", "deepseek-v4-flash", 1_048_576, "★ High-speed coding · DeepSeek V4 Flash", 3, False),
    CuratedModelSpec("deepseek", "deepseek-v3.2", 163_840, "DeepSeek V3.2 · coding & agents", 4, False),
    CuratedModelSpec("deepseek", "deepseek-reasoner", 128_000, "DeepSeek Reasoner (R1)", 5, False),
    CuratedModelSpec("deepseek", "deepseek-chat", 128_000, "DeepSeek Chat (V3)", 6, False),
    # xAI Direct
    CuratedModelSpec("xai", "grok-build-0.1", 256_000, "★ Agentic engineering · Grok Build 0.1", 1, True),
    CuratedModelSpec("xai", "grok-4.7", 500_000, "★ Frontier coding · Grok 4.7", 2, True),
    CuratedModelSpec("xai", "grok-code-fast-1", 256_000, "★ Low-latency coding · Grok Code Fast 1", 3, True),
    CuratedModelSpec("xai", "grok-4.6", 500_000, "Grok 4.6 · 500k context", 4, False),
    CuratedModelSpec("xai", "grok-4.5", 500_000, "Grok 4.5 · 500k context", 5, False),
    CuratedModelSpec("xai", "grok-4.3", 1_000_000, "Grok 4.3 · 1M context", 6, False),
    CuratedModelSpec("xai", "grok-4.20-0309-reasoning", 2_000_000, "Grok 4.20 Reasoning · 2M context", 7, False),
    CuratedModelSpec("xai", "grok-4-1-fast-reasoning-latest", 256_000, "Grok 4.1 Fast Reasoning", 8, False),
    # Mistral Direct
    CuratedModelSpec("mistral", "devstral-2512", 262_144, "★ SWE agent model · Devstral 2512", 1, True),
    CuratedModelSpec("mistral", "devstral-latest", 262_144, "★ SWE agent model · Devstral Latest", 2, False),
    CuratedModelSpec("mistral", "codestral-2508", 256_000, "★ Code generation · Codestral 2508", 3, True),
    CuratedModelSpec("mistral", "codestral-latest", 256_000, "Codestral Latest", 4, False),
    CuratedModelSpec("mistral", "mistral-large-4-0", 1_048_576, "★ Frontier 1M-ctx · Mistral Large 4.0", 5, True),
    CuratedModelSpec("mistral", "mistral-large-2512", 262_144, "Mistral Large (2512)", 6, False),
    CuratedModelSpec("mistral", "mistral-medium-3-5", 262_144, "Mistral Medium 3.5", 7, False),
    CuratedModelSpec("mistral", "mistral-small-2603", 262_144, "Mistral Small (2603)", 8, False),
    # Together AI
    CuratedModelSpec("together", "Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8", 262_144, "★ Open-weight coding · Qwen3 Coder 480B", 1, True),
    CuratedModelSpec("together", "Qwen/Qwen3.5-397B-A17B", 262_144, "Qwen3.5 397B A17B MoE", 2, False),
    CuratedModelSpec("together", "deepseek-ai/DeepSeek-V3.1", 163_840, "DeepSeek V3.1", 3, False),
    CuratedModelSpec("together", "deepseek-ai/DeepSeek-R1", 163_840, "DeepSeek R1", 4, False),
    # Groq
    CuratedModelSpec("groq", "moonshotai/kimi-k2-instruct-0905", 262_144, "★ Ultra-fast coding · Kimi K2 Instruct", 1, True),
    CuratedModelSpec("groq", "qwen/qwen3.6-27b", 262_144, "★ Ultra-fast coding · Qwen3.6 27B", 2, False),
    CuratedModelSpec("groq", "openai/gpt-oss-120b", 131_072, "OpenAI gpt-oss-120b on Groq", 3, False),
)

_PROVIDER_PREFIX: dict[str, str] = {
    "openai": "openai",
    "anthropic": "anthropic",
    "openrouter": "openrouter",
    "gemini": "gemini",
    "groq": "groq",
    "mistral": "mistral",
    "xai": "xai",
    "deepseek": "deepseek",
    "together": "together_ai",
}

ALL_CURATED_SPECS: tuple[CuratedModelSpec, ...] = (
    *(
        CuratedModelSpec("openrouter", model_id, ctx, tag, rank, quick)
        for model_id, ctx, tag, rank, quick in _OPENROUTER_SPECS
    ),
    *_DIRECT_PROVIDER_SPECS,
)

# OpenRouter router IDs whose first segment is literally "openrouter/..." on OpenRouter's API.
OPENROUTER_NATIVE_ROUTERS: frozenset[str] = frozenset(
    {
        "openrouter/auto",
        "openrouter/auto-code",
        "openrouter/auto-beta",
        "openrouter/pareto-code",
        "openrouter/free",
    }
)


def curated_catalog_overlay() -> dict[str, dict[str, Any]]:
    """Return LiteLLM-shaped catalog entries keyed by canonical route."""

    overlay: dict[str, dict[str, Any]] = {}
    for spec in ALL_CURATED_SPECS:
        prefix = _PROVIDER_PREFIX[spec.provider]
        route = f"{prefix}/{spec.model_id}"
        overlay[route] = _entry(
            prefix,
            spec.context_tokens,
            spec.tag,
            spec.rank,
            mode=spec.mode,
        )
    return overlay


def quick_pick_coding_models() -> tuple[CuratedModelSpec, ...]:
    """Featured coding models across providers for the one-step quick picker."""

    return tuple(spec for spec in ALL_CURATED_SPECS if spec.quick_pick)


_CONTEXT_BY_ROUTE: dict[str, int] = {}
_CURATED_BY_ROUTE: dict[str, CuratedModelSpec] = {}
for _spec in ALL_CURATED_SPECS:
    _prefix = _PROVIDER_PREFIX[_spec.provider]
    _route = f"{_prefix}/{_spec.model_id}"
    _CONTEXT_BY_ROUTE[_route] = _spec.context_tokens
    _CURATED_BY_ROUTE[_route] = _spec
    if _spec.provider in {"openai", "anthropic"} or _spec.model_id in OPENROUTER_NATIVE_ROUTERS:
        _CONTEXT_BY_ROUTE.setdefault(_spec.model_id, _spec.context_tokens)
        _CURATED_BY_ROUTE.setdefault(_spec.model_id, _spec)


def known_context_window(model_name: str) -> int | None:
    """Return curated context window when LiteLLM's static table lacks a new model."""

    cleaned = model_name.strip()
    if cleaned in _CONTEXT_BY_ROUTE:
        return _CONTEXT_BY_ROUTE[cleaned]
    return None


@dataclass(frozen=True)
class _RuntimeModelMetadata:
    context_window: int | None = None
    max_output_tokens: int | None = None
    supports_function_calling: bool | None = None
    supports_reasoning: bool | None = None
    media_inputs: tuple[str, ...] | None = None
    supports_stream_options: bool | None = None


_RUNTIME_CAPABILITIES_LOCK = threading.Lock()
_RUNTIME_CAPABILITIES: dict[str, _RuntimeModelMetadata] = {}


def register_runtime_model_capabilities(
    model_id: str,
    *,
    context_window: int | None = None,
    max_output_tokens: int | None = None,
    supports_function_calling: bool | None = None,
    supports_reasoning: bool | None = None,
    media_inputs: tuple[str, ...] | None = None,
    supports_stream_options: bool | None = None,
) -> None:
    """Record live-discovered metadata (e.g. from Ollama /api/show or vLLM /models)."""

    key = model_id.strip().lower()
    if not key:
        return
    with _RUNTIME_CAPABILITIES_LOCK:
        existing = _RUNTIME_CAPABILITIES.get(key)
        _RUNTIME_CAPABILITIES[key] = _RuntimeModelMetadata(
            context_window=(
                context_window
                if isinstance(context_window, int) and context_window > 0
                else (existing.context_window if existing else None)
            ),
            max_output_tokens=(
                max_output_tokens
                if isinstance(max_output_tokens, int) and max_output_tokens > 0
                else (existing.max_output_tokens if existing else None)
            ),
            supports_function_calling=(
                supports_function_calling
                if supports_function_calling is not None
                else (existing.supports_function_calling if existing else None)
            ),
            supports_reasoning=(
                supports_reasoning
                if supports_reasoning is not None
                else (existing.supports_reasoning if existing else None)
            ),
            media_inputs=(
                tuple(media_inputs)
                if media_inputs is not None
                else (existing.media_inputs if existing else None)
            ),
            supports_stream_options=(
                supports_stream_options
                if supports_stream_options is not None
                else (existing.supports_stream_options if existing else None)
            ),
        )


def clear_runtime_model_capabilities() -> None:
    """Clear live-discovered runtime capability cache (primarily for tests)."""

    with _RUNTIME_CAPABILITIES_LOCK:
        _RUNTIME_CAPABILITIES.clear()


def _lookup_runtime_metadata(
    cleaned_model: str, provider: str, base_model: str
) -> _RuntimeModelMetadata | None:
    candidates = [cleaned_model.lower()]
    if provider and base_model:
        candidates.append(f"{provider}/{base_model}".lower())
        if provider == "ollama":
            candidates.append(f"ollama_chat/{base_model}".lower())
    with _RUNTIME_CAPABILITIES_LOCK:
        for candidate in candidates:
            if candidate in _RUNTIME_CAPABILITIES:
                return _RUNTIME_CAPABILITIES[candidate]
    return None


@lru_cache(maxsize=1)
def _litellm_backup_catalog() -> dict[str, dict[str, Any]]:
    """Load LiteLLM's static backup metadata table once without network calls."""

    import json
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        path = distribution("litellm").locate_file(
            "litellm/model_prices_and_context_window_backup.json"
        )
        loaded = json.loads(path.read_text())
    except (PackageNotFoundError, OSError, UnicodeError, json.JSONDecodeError):
        return {}
    if not isinstance(loaded, dict):
        return {}
    return {k: v for k, v in loaded.items() if isinstance(k, str) and isinstance(v, dict)}


_PROVIDER_ALIASES: dict[str, str] = {
    "openai": "openai",
    "anthropic": "anthropic",
    "openrouter": "openrouter",
    "gemini": "gemini",
    "google": "gemini",
    "deepseek": "deepseek",
    "xai": "xai",
    "x-ai": "xai",
    "mistral": "mistral",
    "mistralai": "mistral",
    "groq": "groq",
    "together": "together",
    "together_ai": "together",
    "ollama": "ollama",
    "ollama_chat": "ollama",
    "codex": "codex",
    "azure": "azure",
    "azure_ai": "azure",
    "bedrock": "bedrock",
    "bedrock_converse": "bedrock",
    "perplexity": "perplexity",
    "lmstudio": "lmstudio",
    "lm_studio": "lmstudio",
    "vllm": "vllm",
    "hosted_vllm": "vllm",
    "llamacpp": "llamacpp",
    "llama.cpp": "llamacpp",
    "custom": "custom",
}


def _normalize_provider(provider_id: str | None) -> str | None:
    if not provider_id:
        return None
    cleaned = provider_id.strip().lower()
    return _PROVIDER_ALIASES.get(cleaned, cleaned or None)


def _infer_vendor_from_name(base_lower: str) -> str | None:
    if base_lower.startswith(("gpt-", "chatgpt-", "codex-", "o1", "o3", "o4")):
        return "openai"
    if base_lower.startswith("claude-"):
        return "anthropic"
    if base_lower.startswith(("gemini-", "gemma-")):
        return "gemini"
    if base_lower.startswith("deepseek-"):
        return "deepseek"
    if base_lower.startswith("grok-"):
        return "xai"
    if base_lower.startswith(("devstral", "codestral", "mistral-", "ministral")):
        return "mistral"
    return None


def _parse_model_identity(
    model_id: str, provider_id: str | None
) -> tuple[str, str, str, str]:
    """Return ``(provider, base_model, family_vendor, family_model)``."""

    cleaned = model_id.strip()
    explicit_provider = _normalize_provider(provider_id)
    provider: str | None = explicit_provider
    base_model = cleaned

    if "/" in cleaned:
        first, _, rest = cleaned.partition("/")
        normalized_prefix = _PROVIDER_ALIASES.get(first.lower())
        if normalized_prefix is not None:
            if provider is None:
                provider = normalized_prefix
            base_model = rest

    if provider is None:
        inferred = _infer_vendor_from_name(base_model.lower())
        provider = inferred or "custom"

    family_vendor = provider
    family_model = base_model
    if provider == "openrouter" and "/" in base_model:
        inner_vendor, _, inner_rest = base_model.partition("/")
        family_vendor = _normalize_provider(inner_vendor) or inner_vendor.lower()
        family_model = inner_rest
    elif provider == "codex":
        family_vendor = "openai"
        family_model = base_model
    elif provider == "bedrock" and "claude-" in base_model.lower():
        family_vendor = "anthropic"
        idx = base_model.lower().find("claude-")
        family_model = base_model[idx:]
    elif provider in {"together", "groq"} and "/" in base_model:
        _, _, inner_rest = base_model.partition("/")
        inferred_inner = _infer_vendor_from_name(inner_rest.lower())
        if inferred_inner is not None:
            family_vendor = inferred_inner
        family_model = inner_rest
    elif provider in _LOCAL_PROVIDERS or provider == "custom":
        inferred_inner = _infer_vendor_from_name(base_model.lower())
        if inferred_inner is not None:
            family_vendor = inferred_inner

    return provider, base_model, family_vendor, family_model


def _lookup_litellm_metadata(
    cleaned: str,
    provider: str,
    base_model: str,
    family_vendor: str,
    family_model: str,
) -> tuple[dict[str, Any] | None, bool]:
    """Return ``(metadata, is_exact_route_match)`` from LiteLLM's backup table."""

    table = _litellm_backup_catalog()
    if not table:
        return None, False

    exact_candidates: list[str] = [cleaned]
    if provider == "openai":
        exact_candidates.extend([base_model, f"openai/{base_model}"])
    elif provider == "anthropic":
        exact_candidates.extend([base_model, f"anthropic/{base_model}"])
    elif provider == "together":
        exact_candidates.extend([f"together_ai/{base_model}", base_model])
    elif provider == "openrouter":
        exact_candidates.append(f"openrouter/{base_model}")
    elif provider in _PROVIDER_PREFIX:
        prefix = _PROVIDER_PREFIX[provider]
        exact_candidates.extend([f"{prefix}/{base_model}", base_model])
    elif provider in {"azure", "bedrock", "perplexity"}:
        exact_candidates.extend([f"{provider}/{base_model}", base_model])

    for candidate in exact_candidates:
        if candidate in table:
            return table[candidate], True

    # Never borrow cloud model limits/capabilities for local or custom endpoints.
    if provider in _LOCAL_PROVIDERS or provider == "custom":
        return None, False

    # Family fallback (for OpenRouter, Codex, or dotted Anthropic IDs like claude-sonnet-4.6)
    family_candidates: list[str] = [family_model]
    if family_vendor == "anthropic" and "." in family_model:
        dashed = re.sub(r"(\d)\.(\d)", r"\1-\2", family_model)
        family_candidates.extend([dashed, f"anthropic/{dashed}"])
    if family_vendor in _PROVIDER_PREFIX:
        family_candidates.append(f"{_PROVIDER_PREFIX[family_vendor]}/{family_model}")
    for candidate in family_candidates:
        if candidate in table:
            return table[candidate], False

    return None, False


def _lookup_curated_spec(
    cleaned: str, provider: str, base_model: str, family_model: str
) -> CuratedModelSpec | None:
    if provider in _LOCAL_PROVIDERS or provider == "custom":
        return None
    if cleaned in _CURATED_BY_ROUTE:
        return _CURATED_BY_ROUTE[cleaned]
    if provider in _PROVIDER_PREFIX:
        route = f"{_PROVIDER_PREFIX[provider]}/{base_model}"
        if route in _CURATED_BY_ROUTE:
            return _CURATED_BY_ROUTE[route]
    if provider == "codex":
        for key in (f"openai/{family_model}", family_model):
            if key in _CURATED_BY_ROUTE:
                return _CURATED_BY_ROUTE[key]
    if base_model in _CURATED_BY_ROUTE:
        return _CURATED_BY_ROUTE[base_model]
    return None


_RESPONSES_MODEL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^gpt-\d+(?:\.\d+)?-codex(?:$|-)", re.IGNORECASE),
    re.compile(r"^codex-mini(?:$|-)", re.IGNORECASE),
    re.compile(r"^o[13]-pro(?:$|-)", re.IGNORECASE),
    re.compile(r"^o[34](?:-mini)?-deep-research(?:$|-)", re.IGNORECASE),
    re.compile(r"^gpt-5(?:\.\d+)?-pro(?:$|-)", re.IGNORECASE),
)


def _resolve_client_type(
    provider: str,
    family_model: str,
    curated_spec: CuratedModelSpec | None,
    litellm_meta: dict[str, Any] | None,
    litellm_exact: bool,
) -> ClientType:
    if provider not in {"openai", "azure"}:
        return "chat"
    if litellm_exact and litellm_meta and litellm_meta.get("mode") == "responses":
        return "responses"
    if curated_spec is not None and curated_spec.provider == provider and curated_spec.mode == "responses":
        return "responses"
    base_lower = family_model.lower()
    if any(pattern.search(base_lower) for pattern in _RESPONSES_MODEL_PATTERNS):
        return "responses"
    return "chat"


_GPT_ASTRA_SOL = frozenset({"gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol"})
_CLAUDE_ADAPTIVE = frozenset({
    "claude-fable-5-2", "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"
})
_GEMINI_4 = frozenset({"gemini-4-neon", "gemini-4-hydrogen", "gemini-4-carbon", "gemini-4-argon"})
_EXTENDED_EFFORTS = ("low", "medium", "high", "xhigh")


def _resolve_reasoning_profile(
    provider: str,
    family_vendor: str,
    family_model: str,
    litellm_meta: dict[str, Any] | None,
    runtime_meta: _RuntimeModelMetadata | None,
) -> tuple[bool, tuple[str, ...], int | None]:
    """Return ``(supports_reasoning, supported_efforts, min_reasoning_max_tokens)``."""

    lower = family_model.lower()

    if provider in _LOCAL_PROVIDERS or provider == "custom":
        if runtime_meta is not None and runtime_meta.supports_reasoning is not None:
            supports = runtime_meta.supports_reasoning
        else:
            supports = any(
                token in lower
                for token in ("deepseek-r1", "qwq", "qwen3", "thinking", "reasoner", "gpt-oss")
            )
        # Local/custom OpenAI-compatible servers frequently reject reasoning_effort with HTTP 400.
        return supports, (), (DEFAULT_MIN_REASONING_MAX_TOKENS if supports else None)

    if provider == "codex":
        return True, ("low", "medium", "high", "xhigh"), None

    if family_vendor == "openai":
        if lower.removesuffix("-pro") in _GPT_ASTRA_SOL:
            return True, _EXTENDED_EFFORTS, DEFAULT_MIN_REASONING_MAX_TOKENS
        if lower.startswith(("gpt-4", "gpt-3.5", "chatgpt-")) or "-chat" in lower:
            return False, (), None
        if re.match(r"^o[134](?:$|-)", lower):
            return True, ("low", "medium", "high"), DEFAULT_MIN_REASONING_MAX_TOKENS
        if lower.startswith("codex-mini"):
            return True, ("low", "medium", "high"), DEFAULT_MIN_REASONING_MAX_TOKENS
        if re.match(r"^gpt-(?:5\.[2-9]|6(?:\.\d+)?)", lower):
            if "-codex" in lower or "-pro" in lower:
                efforts: tuple[str, ...] = ("low", "medium", "high", "xhigh")
            else:
                efforts = ("none", "minimal", "low", "medium", "high", "xhigh")
            return True, efforts, DEFAULT_MIN_REASONING_MAX_TOKENS
        if lower.startswith("gpt-5.1"):
            efforts = (
                ("low", "medium", "high")
                if "-codex" in lower
                else ("none", "minimal", "low", "medium", "high")
            )
            return True, efforts, DEFAULT_MIN_REASONING_MAX_TOKENS
        if lower.startswith("gpt-5"):
            return True, ("minimal", "low", "medium", "high"), DEFAULT_MIN_REASONING_MAX_TOKENS
        if "gpt-oss" in lower:
            return True, ("low", "medium", "high"), DEFAULT_MIN_REASONING_MAX_TOKENS

    if family_vendor == "anthropic":
        if lower.replace(".", "-") in _CLAUDE_ADAPTIVE:
            return True, _EXTENDED_EFFORTS, DEFAULT_MIN_REASONING_MAX_TOKENS
        if re.match(r"^claude-(?:3(?:\.5)?-(?:opus|sonnet|haiku))", lower):
            return False, (), None
        if lower.startswith("claude-"):
            return True, ("low", "medium", "high"), DEFAULT_MIN_REASONING_MAX_TOKENS

    if family_vendor == "gemini":
        if lower in {"gemini-4-neon", "gemini-4-hydrogen"}:
            return True, _EXTENDED_EFFORTS, DEFAULT_MIN_REASONING_MAX_TOKENS
        if re.match(r"^gemini-(?:2\.5|3(?:\.\d+)?|4(?:\.\d+)?)", lower):
            if "flash" in lower:
                efforts = ("none", "low", "medium", "high")
            else:
                efforts = ("low", "medium", "high")
            return True, efforts, DEFAULT_MIN_REASONING_MAX_TOKENS
        return False, (), None

    if family_vendor == "deepseek":
        is_reasoning = any(
            token in lower for token in ("reasoner", "deepseek-r1", "v4-pro")
        )
        if not is_reasoning:
            return False, (), None
        # Direct DeepSeek API rejects reasoning_effort; OpenRouter accepts low/medium/high.
        efforts = ("low", "medium", "high") if provider == "openrouter" else ()
        return True, efforts, DEFAULT_MIN_REASONING_MAX_TOKENS

    if family_vendor == "xai":
        if "grok-3-mini" in lower:
            return True, ("low", "high"), DEFAULT_MIN_REASONING_MAX_TOKENS
        if "reasoning" in lower or lower.startswith(("grok-4", "grok-build")):
            efforts = ("low", "medium", "high") if provider == "openrouter" else ()
            return True, efforts, DEFAULT_MIN_REASONING_MAX_TOKENS
        return False, (), None

    if litellm_meta and litellm_meta.get("supports_reasoning") is True:
        efforts = ("low", "medium", "high") if provider == "openrouter" else ()
        return True, efforts, DEFAULT_MIN_REASONING_MAX_TOKENS

    if any(token in lower for token in (":thinking", "thinking", "reasoner", "-r1")):
        efforts = ("low", "medium", "high") if provider == "openrouter" else ()
        return True, efforts, DEFAULT_MIN_REASONING_MAX_TOKENS

    return False, (), None


def _resolve_media_inputs(
    family_vendor: str,
    family_model: str,
    litellm_meta: dict[str, Any] | None,
    runtime_meta: _RuntimeModelMetadata | None,
) -> tuple[str, ...]:
    if runtime_meta is not None and runtime_meta.media_inputs is not None:
        return runtime_meta.media_inputs
    if litellm_meta:
        media: list[str] = []
        if litellm_meta.get("supports_vision") is True:
            media.append("image")
        if litellm_meta.get("supports_pdf_input") is True:
            media.append("pdf")
        if litellm_meta.get("supports_audio_input") is True:
            media.append("audio")
        if litellm_meta.get("supports_video_input") is True:
            media.append("video")
        if media:
            return tuple(media)
    lower = family_model.lower()
    if family_vendor == "anthropic" and lower.startswith("claude-"):
        return ("image", "pdf")
    if family_vendor == "openai" and lower.startswith(("gpt-4o", "gpt-4.1", "gpt-5", "gpt-6", "o3", "o4")):
        return ("image", "pdf")
    if family_vendor == "gemini" and lower.startswith("gemini-"):
        return ("image", "pdf", "audio", "video")
    if "kimi-k2.5" in lower or "kimi-k3" in lower:
        return ("image",)
    return ()


_SMALL_TIER_RE = re.compile(
    r"(?:^|[-_/:.])(?:nano|mini|haiku|flash-lite|flash|small|ministral|scout|lite)(?:$|[-_/:.])"
    r"|gpt-3\.5|:free|(?:^|[-_/:])(?:[1-9]|1[0-4]|20)b(?:$|[-_/:])",
    re.IGNORECASE,
)


def _resolve_model_tier(provider: str, family_model: str) -> ModelTier:
    if provider in _LOCAL_PROVIDERS:
        return "local"
    lower = family_model.lower()
    if _SMALL_TIER_RE.search(lower):
        return "small"
    frontier_tokens = (
        "opus",
        "fable",
        "sonnet-4",
        "sonnet-5",
        "gpt-5",
        "gpt-6",
        "codex",
        "o1",
        "o3",
        "gemini-2.5-pro",
        "gemini-3.1-pro",
        "gemini-3-pro",
        "gemini-4-hydrogen",
        "gemini-4-carbon",
        "gemini-4-neon",
        "deepseek-v4-pro",
        "deepseek-r1",
        "deepseek-reasoner",
        "grok-4",
        "grok-build",
        "qwen4-max",
        "qwen3-coder",
        "devstral",
        "mistral-large",
        "kimi-k3",
        "glm-5",
        "minimax-m3",
        "auto-code",
    )
    if any(token in lower for token in frontier_tokens):
        return "frontier"
    return "standard"


def _resolve_prompt_cache_strategy(provider: str, family_vendor: str) -> str:
    if provider in _LOCAL_PROVIDERS or provider == "custom":
        return "none"
    if provider == "anthropic" or family_vendor == "anthropic":
        return "anthropic"
    if provider in {"openai", "azure", "codex"} or family_vendor == "openai":
        return "openai"
    if provider == "gemini" or family_vendor == "gemini":
        return "gemini"
    if provider == "deepseek":
        return "deepseek"
    return "auto"


def resolve_model_capabilities(
    model_id: str,
    provider_id: str | None = None,
    runtime_context_window: int | None = None,
) -> ModelCapabilities:
    """Resolve structured capabilities for any provider/model identifier.

    Combines explicit runtime context overrides, live-discovered runtime metadata
    (e.g. Ollama ``/api/show`` or vLLM ``/models``), LiteLLM's static catalog,
    Noah's curated coding catalog, and provider/family rules.
    """

    cleaned = model_id.strip()
    provider, base_model, family_vendor, family_model = _parse_model_identity(cleaned, provider_id)
    runtime_meta = _lookup_runtime_metadata(cleaned, provider, base_model)
    curated_spec = _lookup_curated_spec(cleaned, provider, base_model, family_model)
    litellm_meta, litellm_exact = _lookup_litellm_metadata(
        cleaned, provider, base_model, family_vendor, family_model
    )

    client_type = _resolve_client_type(
        provider, family_model, curated_spec, litellm_meta, litellm_exact
    )

    # Context window precedence: explicit runtime override > discovered runtime metadata
    # > LiteLLM max_input_tokens > curated catalog > conservative local fallback.
    context_window: int | None = None
    if isinstance(runtime_context_window, int) and runtime_context_window > 0:
        context_window = runtime_context_window
    elif runtime_meta is not None and runtime_meta.context_window is not None:
        context_window = runtime_meta.context_window
    else:
        litellm_cw = litellm_meta.get("max_input_tokens") if litellm_meta else None
        if isinstance(litellm_cw, int) and litellm_cw > 0:
            context_window = litellm_cw
        elif curated_spec is not None and curated_spec.context_tokens > 0:
            context_window = curated_spec.context_tokens
        elif provider in _LOCAL_PROVIDERS:
            context_window = DEFAULT_LOCAL_CONTEXT_WINDOW

    # The synchronous Gemini endpoint has a smaller output limit than long decode.
    # OpenAI's 1.05M total window reserves 128k for output on direct routes.
    modern_gpt = provider == "openai" and family_model in _GPT_ASTRA_SOL
    modern_claude = provider == "anthropic" and family_model in _CLAUDE_ADAPTIVE
    modern_gemini = provider == "gemini" and family_model in _GEMINI_4
    max_output_tokens: int | None = None
    if runtime_meta is not None and runtime_meta.max_output_tokens is not None:
        max_output_tokens = runtime_meta.max_output_tokens
    elif modern_gemini:
        max_output_tokens = 65_536
    elif modern_gpt or modern_claude:
        max_output_tokens = 128_000
    elif litellm_meta:
        raw_max_out = litellm_meta.get("max_output_tokens") or litellm_meta.get("max_tokens")
        if isinstance(raw_max_out, int) and raw_max_out > 0:
            max_output_tokens = raw_max_out

    supports_reasoning, supported_efforts, min_reasoning_max_tokens = _resolve_reasoning_profile(
        provider, family_vendor, family_model, litellm_meta, runtime_meta
    )

    if runtime_meta is not None and runtime_meta.supports_function_calling is not None:
        supports_function_calling = runtime_meta.supports_function_calling
    elif litellm_meta and isinstance(litellm_meta.get("supports_function_calling"), bool):
        supports_function_calling = bool(litellm_meta["supports_function_calling"])
    else:
        supports_function_calling = True

    if runtime_meta is not None and runtime_meta.supports_stream_options is not None:
        supports_stream_options = runtime_meta.supports_stream_options
    elif client_type == "responses" or provider in _NO_STREAM_OPTIONS_PROVIDERS:
        supports_stream_options = False
    else:
        supports_stream_options = True

    media_inputs = _resolve_media_inputs(family_vendor, family_model, litellm_meta, runtime_meta)
    model_tier = _resolve_model_tier(provider, family_model)
    prompt_cache_strategy = _resolve_prompt_cache_strategy(provider, family_vendor)

    return ModelCapabilities(
        client_type=client_type,
        context_window=context_window,
        max_output_tokens=max_output_tokens,
        supports_reasoning=supports_reasoning,
        supports_sampling=not (modern_gpt or modern_claude or modern_gemini),
        supported_reasoning_efforts=supported_efforts,
        supports_function_calling=supports_function_calling,
        supports_stream_options=supports_stream_options,
        min_reasoning_max_tokens=min_reasoning_max_tokens,
        media_inputs=media_inputs,
        model_tier=model_tier,
        prompt_cache_strategy=prompt_cache_strategy,
    )
