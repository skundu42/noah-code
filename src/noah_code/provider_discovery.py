"""Bounded model discovery for explicit, user-selected provider setup.

Live inventory uses Ollama's /api/tags + /api/show, local OpenAI-compatible
runtimes (LM Studio, vLLM, llama.cpp), or configured cloud provider model-list
APIs (OpenAI, OpenRouter, Anthropic, Gemini, Groq, DeepSeek, Mistral, xAI,
Together). Offline or unconfigured providers fall back cleanly to the bundled
LiteLLM + curated catalog without leaking credentials or response bodies.
"""

from __future__ import annotations

import os
import re
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, TypeGuard

if TYPE_CHECKING:
    import httpx


def _httpx() -> Any:
    """Return a monkeypatched module-level ``httpx`` or import it lazily."""

    override = globals().get("httpx")
    if override is not None:
        return override
    import httpx

    return httpx

_MAX_RESPONSE_BYTES = 1_000_000
_OPENROUTER_MAX_RESPONSE_BYTES = 5_000_000
_OLLAMA_SHOW_MAX_BYTES = 512_000
_OLLAMA_MAX_SHOW_PROBES = 24
_OLLAMA_SHOW_CONCURRENCY = 4
_OLLAMA_SHOW_CACHE_MAX = 256
_MAX_MODELS = 500
_OPENROUTER_MAX_MODELS = 800
_CHAT_MODES = frozenset({"chat", "responses"})
_NOISY_MODEL_TOKENS = (
    "-audio",
    "-tts",
    "whisper",
    "moderation",
    "prompt-guard",
    "llama-guard",
    "lyria-",
    "-image",
    "-realtime",
    "-transcribe",
    "embedding",
    "text-embed",
    "imagen-",
    "veo-",
)
_ANTHROPIC_API_VERSION = "2023-06-01"
_NUM_CTX_RE = re.compile(r"^\s*num_ctx\s+(\d+)\b", re.MULTILINE)

LOCAL_OPENAI_RUNTIMES: tuple[tuple[str, str, str, str], ...] = (
    ("lmstudio", "LM Studio", "LM_STUDIO_API_BASE", "http://localhost:1234/v1"),
    ("vllm", "vLLM", "VLLM_API_BASE", "http://localhost:8000/v1"),
    ("llamacpp", "llama.cpp", "LLAMACPP_API_BASE", "http://localhost:8080/v1"),
)
_LOCAL_RUNTIME_MAP: dict[str, tuple[str, str, str]] = {
    key: (label, env_var, default_url)
    for key, label, env_var, default_url in LOCAL_OPENAI_RUNTIMES
}


@dataclass(frozen=True)
class ModelInfo:
    id: str
    description: str


@dataclass(frozen=True)
class ModelDiscoveryResult:
    models: tuple[ModelInfo, ...]
    source: str
    message: str


@dataclass(frozen=True)
class OllamaModelDetails:
    """Structured metadata extracted from Ollama's ``/api/show`` endpoint."""

    model: str
    context_length: int | None = None
    capabilities: tuple[str, ...] = ()
    supports_tools: bool | None = None
    supports_vision: bool = False
    supports_thinking: bool = False


@dataclass(frozen=True)
class LocalRuntimeInfo:
    """Reachable local OpenAI-compatible inference server and its loaded models."""

    runtime: str
    label: str
    base_url: str
    models: tuple[ModelInfo, ...]


_OLLAMA_SHOW_CACHE: OrderedDict[tuple[str, str, str], OllamaModelDetails] = OrderedDict()


def clear_ollama_show_cache() -> None:
    """Clear cached Ollama ``/api/show`` probe results (primarily for tests)."""

    _OLLAMA_SHOW_CACHE.clear()


@lru_cache(maxsize=1)
def _bundled_catalog() -> dict[str, Any]:
    """Read the pinned package's fallback data plus Noah's curated coding catalog."""

    import json
    from importlib.metadata import PackageNotFoundError, distribution

    from noah_code.model_catalog import curated_catalog_overlay

    payload: dict[str, Any] = {}
    try:
        path = distribution("litellm").locate_file(
            "litellm/model_prices_and_context_window_backup.json"
        )
        loaded = json.loads(path.read_text())
        if isinstance(loaded, dict):
            payload = loaded
    except (PackageNotFoundError, OSError, UnicodeError, json.JSONDecodeError):
        payload = {}
    merged = dict(payload)
    for route, meta in curated_catalog_overlay().items():
        existing = merged.get(route)
        merged[route] = {**(existing if isinstance(existing, dict) else {}), **meta}
    return merged


def _valid_model_id(value: Any) -> TypeGuard[str]:
    return (
        isinstance(value, str)
        and 0 < len(value) <= 256
        and not any(character.isspace() or ord(character) < 32 for character in value)
    )


def _is_noisy_non_coding_model(model_id: str) -> bool:
    lowered = model_id.lower()
    return (
        model_id.startswith("ft:")
        or model_id.endswith(":batch")
        or model_id in {"container", "aqa"}
        or any(token in lowered for token in _NOISY_MODEL_TOKENS)
    )


def catalog_models(provider: str) -> tuple[ModelInfo, ...]:
    """Offer known chat models, clearly distinguished from live availability."""

    if provider in {"custom", "ollama", "azure", "bedrock", "codex", *_LOCAL_RUNTIME_MAP}:
        # Installed tags and cloud deployment identifiers are user-specific.
        return ()
    from noah_code.providers import provider_preset

    prefix = provider_preset(provider).prefix
    limit = _OPENROUTER_MAX_MODELS if provider == "openrouter" else _MAX_MODELS
    models: dict[str, ModelInfo] = {}
    ranks: dict[str, int] = {}
    for route, metadata in _bundled_catalog().items():
        if not isinstance(metadata, dict) or metadata.get("litellm_provider") != prefix:
            continue
        if metadata.get("mode") not in _CHAT_MODES:
            continue
        if metadata.get("supports_function_calling") is False:
            continue
        model_id = route.removeprefix(f"{prefix}/")
        if not _valid_model_id(model_id) or _is_noisy_non_coding_model(model_id):
            continue
        raw_rank = metadata.get("_curated_rank")
        rank = int(raw_rank) if isinstance(raw_rank, int) else 10_000
        if model_id in ranks and ranks[model_id] < rank:
            continue
        curated_tag = metadata.get("_curated_tag")
        context = metadata.get("max_input_tokens")
        if isinstance(curated_tag, str) and curated_tag:
            parts = [curated_tag]
            if isinstance(context, int) and context > 0:
                parts.append(f"{context:,} input tokens")
            parts.append("Bundled catalog · account access not checked")
            description = " · ".join(parts)
        else:
            description = "Bundled catalog · account access not checked"
            if isinstance(context, int) and context > 0:
                description += f" · {context:,} input tokens"
        ranks[model_id] = rank
        models[model_id] = ModelInfo(model_id, description)
    ordered_keys = sorted(models, key=lambda key: (ranks[key], key))[:limit]
    return tuple(models[key] for key in ordered_keys)


class _DiscoveryError(Exception):
    """A safe, actionable error which never includes response bodies or keys."""


def _validate_header_secret(secret: str) -> None:
    if any(ord(character) < 32 or ord(character) == 127 for character in secret):
        raise _DiscoveryError("The configured API key contains invalid control characters.")


async def _fetch_inventory(
    url: str,
    *,
    api_key: str | None,
    timeout: float,
    transport: httpx.AsyncBaseTransport | None,
    max_bytes: int = _MAX_RESPONSE_BYTES,
    extra_headers: Mapping[str, str] | None = None,
    allow_list_payload: bool = False,
) -> dict[str, Any] | list[Any]:
    import asyncio
    import json

    httpx_mod = _httpx()
    headers: dict[str, str] = {"Accept": "application/json"}
    if extra_headers:
        for key, value in extra_headers.items():
            _validate_header_secret(value)
            headers[key] = value
    if api_key:
        _validate_header_secret(api_key)
        headers.setdefault("Authorization", f"Bearer {api_key}")
    async with asyncio.timeout(timeout):
        async with httpx_mod.AsyncClient(
            timeout=timeout, follow_redirects=False, transport=transport, trust_env=False
        ) as client:
            async with client.stream("GET", url, headers=headers) as response:
                if response.status_code in {401, 403}:
                    raise _DiscoveryError(
                        "Model discovery was denied; check the API key and model-list permission."
                    )
                if response.is_redirect:
                    raise _DiscoveryError(
                        "Model discovery refused a redirect; enter the endpoint's final API base URL."
                    )
                if response.status_code == 404:
                    raise _DiscoveryError(
                        "The endpoint has no model-list API; check its base URL or enter a model manually."
                    )
                if response.status_code == 429:
                    raise _DiscoveryError(
                        "Model discovery was rate limited; retry later or enter a model manually."
                    )
                if response.is_error:
                    raise _DiscoveryError(
                        f"Model discovery returned HTTP {response.status_code}; check the endpoint or enter a model manually."
                    )
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(body) + len(chunk) > max_bytes:
                        raise _DiscoveryError(
                            "The model list is too large; enter a model manually."
                        )
                    body.extend(chunk)
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeError) as exc:
        raise _DiscoveryError(
            "The model-list endpoint returned invalid JSON; check its API base URL."
        ) from exc
    if isinstance(payload, dict):
        return payload
    if allow_list_payload and isinstance(payload, list):
        return payload
    raise _DiscoveryError("The model-list endpoint returned an unexpected response.")


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    return None


def _extract_openai_compat_context(item: Mapping[str, Any]) -> int | None:
    for key in (
        "loaded_context_length",
        "max_model_len",
        "max_context_length",
        "context_length",
        "context_window",
        "inputTokenLimit",
    ):
        found = _positive_int(item.get(key))
        if found is not None:
            return found
    meta = item.get("meta")
    if isinstance(meta, Mapping):
        for key in ("n_ctx", "n_ctx_train", "context_length"):
            found = _positive_int(meta.get(key))
            if found is not None:
                return found
    return None


def _parse_ollama_show(model_id: str, payload: Mapping[str, Any]) -> OllamaModelDetails:
    context_length: int | None = None

    # Explicit Modelfile num_ctx parameter overrides model architectural max context.
    parameters = payload.get("parameters")
    if isinstance(parameters, str):
        match = _NUM_CTX_RE.search(parameters)
        if match:
            parsed_ctx = int(match.group(1))
            if parsed_ctx > 0:
                context_length = parsed_ctx

    model_info = payload.get("model_info")
    if context_length is None and isinstance(model_info, Mapping):
        for key, value in model_info.items():
            if isinstance(key, str) and key.endswith(".context_length"):
                found = _positive_int(value)
                if found is not None:
                    context_length = found
                    break
    if context_length is None:
        context_length = _positive_int(payload.get("context_length"))

    raw_caps = payload.get("capabilities")
    supports_tools: bool | None = None
    supports_vision = False
    supports_thinking = False
    if isinstance(raw_caps, list):
        lowered_caps = {str(cap).strip().lower() for cap in raw_caps if isinstance(cap, str)}
        supports_tools = "tools" in lowered_caps
        supports_vision = "vision" in lowered_caps
        supports_thinking = "thinking" in lowered_caps
    else:
        template = str(payload.get("template") or "")
        if ".Tools" in template:
            supports_tools = True
        if isinstance(model_info, Mapping) and any(
            isinstance(key, str) and ".vision." in key.lower() for key in model_info
        ):
            supports_vision = True
        if payload.get("projector_info"):
            supports_vision = True
        lowered_id = model_id.lower()
        if "<think>" in template or any(
            token in lowered_id for token in ("deepseek-r1", "qwq", "qwen3", "thinking")
        ):
            supports_thinking = True

    caps: list[str] = []
    if supports_tools:
        caps.append("tools")
    if supports_vision:
        caps.append("vision")
    if supports_thinking:
        caps.append("thinking")

    return OllamaModelDetails(
        model=model_id,
        context_length=context_length,
        capabilities=tuple(caps),
        supports_tools=supports_tools,
        supports_vision=supports_vision,
        supports_thinking=supports_thinking,
    )


def _register_ollama_details(details: OllamaModelDetails) -> None:
    from noah_code.model_catalog import register_runtime_model_capabilities

    media: tuple[str, ...] = ("image",) if details.supports_vision else ()
    register_runtime_model_capabilities(
        f"ollama/{details.model}",
        context_window=details.context_length,
        supports_function_calling=details.supports_tools,
        supports_reasoning=details.supports_thinking,
        media_inputs=media,
        supports_stream_options=False,
    )


async def probe_ollama_model_details(
    model_id: str,
    *,
    base_url: str | None = None,
    cache_version: str = "",
    timeout: float = 2.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> OllamaModelDetails | None:
    """Query Ollama's ``/api/show`` for real context length and capabilities.

    Bounded, cached by ``(endpoint_root, model_id, cache_version)``, and
    fault-tolerant: network errors, non-200 responses, or malformed JSON return
    ``None`` without interrupting model discovery.
    """

    if not _valid_model_id(model_id) or timeout <= 0:
        return None
    from noah_code.providers import validate_provider_base_url

    try:
        endpoint = validate_provider_base_url(
            base_url or os.environ.get("OLLAMA_API_BASE") or "http://localhost:11434"
        )
    except ValueError:
        return None
    endpoint_root = endpoint.removesuffix("/v1")
    cache_key = (endpoint_root, model_id, cache_version)
    cached = _OLLAMA_SHOW_CACHE.get(cache_key)
    if cached is not None:
        _OLLAMA_SHOW_CACHE.move_to_end(cache_key)
        _register_ollama_details(cached)
        return cached

    import asyncio
    import json

    httpx_mod = _httpx()
    url = f"{endpoint_root}/api/show"
    try:
        async with asyncio.timeout(timeout):
            async with httpx_mod.AsyncClient(
                timeout=timeout, follow_redirects=False, transport=transport, trust_env=False
            ) as client:
                async with client.stream(
                    "POST",
                    url,
                    headers={"Accept": "application/json"},
                    json={"name": model_id, "model": model_id},
                ) as response:
                    if response.is_redirect or response.is_error:
                        return None
                    body = bytearray()
                    async for chunk in response.aiter_bytes():
                        if len(body) + len(chunk) > _OLLAMA_SHOW_MAX_BYTES:
                            return None
                        body.extend(chunk)
        payload = json.loads(body)
    except (TimeoutError, httpx_mod.HTTPError, ValueError, UnicodeError, OSError):
        return None
    if not isinstance(payload, dict):
        return None

    details = _parse_ollama_show(model_id, payload)
    _OLLAMA_SHOW_CACHE[cache_key] = details
    _OLLAMA_SHOW_CACHE.move_to_end(cache_key)
    while len(_OLLAMA_SHOW_CACHE) > _OLLAMA_SHOW_CACHE_MAX:
        _OLLAMA_SHOW_CACHE.popitem(last=False)
    _register_ollama_details(details)
    return details


def _format_ollama_description(details: OllamaModelDetails | None) -> str:
    if details is None:
        return "Installed in Ollama · tool support not checked"
    parts = ["Installed in Ollama"]
    if details.context_length is not None:
        parts.append(f"{details.context_length:,} input tokens")
    if details.capabilities:
        parts.append(", ".join(details.capabilities))
    elif details.supports_tools is False:
        parts.append("no native tools")
    elif details.context_length is None:
        parts.append("tool support not checked")
    return " · ".join(parts)


async def _enrich_ollama_models(
    entries: list[tuple[str, str]],
    *,
    endpoint_root: str,
    timeout: float,
    transport: httpx.AsyncBaseTransport | None,
) -> dict[str, OllamaModelDetails]:
    if not entries or timeout <= 0:
        return {}
    import asyncio

    semaphore = asyncio.Semaphore(_OLLAMA_SHOW_CONCURRENCY)
    results: dict[str, OllamaModelDetails] = {}

    async def _probe_one(model_id: str, cache_version: str) -> None:
        async with semaphore:
            details = await probe_ollama_model_details(
                model_id,
                base_url=endpoint_root,
                cache_version=cache_version,
                timeout=timeout,
                transport=transport,
            )
            if details is not None:
                results[model_id] = details

    try:
        async with asyncio.timeout(timeout):
            await asyncio.gather(
                *(
                    _probe_one(model_id, cache_version)
                    for model_id, cache_version in entries[:_OLLAMA_MAX_SHOW_PROBES]
                )
            )
    except TimeoutError:
        pass
    return results


async def detect_local_runtimes(
    *,
    candidates: Sequence[tuple[str, str, str]] | None = None,
    timeout: float = 1.5,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[LocalRuntimeInfo, ...]:
    """Probe local OpenAI-compatible runtimes (LM Studio, vLLM, llama.cpp).

    Runs bounded concurrent probes against configured or default localhost URLs
    and returns only reachable runtimes. Never raises on offline/refused ports.
    """

    if not 0 < timeout <= 30:
        raise ValueError("discovery timeout must be greater than zero and at most 30 seconds")

    import asyncio

    from noah_code.model_catalog import register_runtime_model_capabilities
    from noah_code.providers import validate_provider_base_url

    httpx_mod = _httpx()
    probe_targets: list[tuple[str, str, str]] = (
        list(candidates)
        if candidates is not None
        else [
            (key, label, os.environ.get(env_var) or default_url)
            for key, label, env_var, default_url in LOCAL_OPENAI_RUNTIMES
        ]
    )

    async def _probe(runtime: str, label: str, raw_url: str) -> LocalRuntimeInfo | None:
        try:
            endpoint = validate_provider_base_url(raw_url)
            payload = await _fetch_inventory(
                f"{endpoint}/models",
                api_key=None,
                timeout=timeout,
                transport=transport,
                max_bytes=_MAX_RESPONSE_BYTES,
            )
        except (ValueError, TimeoutError, httpx_mod.HTTPError, _DiscoveryError, OSError):
            return None
        if not isinstance(payload, dict):
            return None
        values = payload.get("data")
        if not isinstance(values, list):
            return None
        discovered: dict[str, ModelInfo] = {}
        for item in values:
            if not isinstance(item, dict):
                continue
            model_id = item.get("id")
            if not _valid_model_id(model_id):
                continue
            ctx = _extract_openai_compat_context(item)
            if ctx is not None:
                register_runtime_model_capabilities(
                    f"{runtime}/{model_id}",
                    context_window=ctx,
                    supports_stream_options=False,
                )
                desc = f"{label} · {ctx:,} input tokens"
            else:
                desc = f"{label} · tool support not checked"
            discovered[model_id] = ModelInfo(model_id, desc)
            if len(discovered) >= _MAX_MODELS:
                break
        ordered = tuple(discovered[key] for key in sorted(discovered))
        return LocalRuntimeInfo(
            runtime=runtime,
            label=label,
            base_url=endpoint,
            models=ordered,
        )

    probed = await asyncio.gather(
        *(_probe(runtime, label, raw_url) for runtime, label, raw_url in probe_targets)
    )
    return tuple(info for info in probed if info is not None)


@dataclass(frozen=True)
class _CloudEndpointSpec:
    url: str
    override_envs: tuple[str, ...]
    list_key: str = "data"
    allow_list_payload: bool = False
    max_bytes: int = _MAX_RESPONSE_BYTES
    max_models: int = _MAX_MODELS


_CLOUD_ENDPOINTS: dict[str, _CloudEndpointSpec] = {
    "openai": _CloudEndpointSpec(
        url="https://api.openai.com/v1/models",
        override_envs=("OPENAI_API_BASE", "OPENAI_BASE_URL"),
    ),
    "openrouter": _CloudEndpointSpec(
        url="https://openrouter.ai/api/v1/models",
        override_envs=("OPENROUTER_API_BASE",),
        max_bytes=_OPENROUTER_MAX_RESPONSE_BYTES,
        max_models=_OPENROUTER_MAX_MODELS,
    ),
    "anthropic": _CloudEndpointSpec(
        url="https://api.anthropic.com/v1/models",
        override_envs=("ANTHROPIC_API_BASE", "ANTHROPIC_BASE_URL"),
    ),
    "gemini": _CloudEndpointSpec(
        url="https://generativelanguage.googleapis.com/v1beta/models",
        override_envs=("GEMINI_API_BASE", "GOOGLE_API_BASE"),
        list_key="models",
    ),
    "groq": _CloudEndpointSpec(
        url="https://api.groq.com/openai/v1/models",
        override_envs=("GROQ_API_BASE",),
    ),
    "deepseek": _CloudEndpointSpec(
        url="https://api.deepseek.com/v1/models",
        override_envs=("DEEPSEEK_API_BASE",),
    ),
    "mistral": _CloudEndpointSpec(
        url="https://api.mistral.ai/v1/models",
        override_envs=("MISTRAL_API_BASE",),
    ),
    "xai": _CloudEndpointSpec(
        url="https://api.x.ai/v1/models",
        override_envs=("XAI_API_BASE",),
    ),
    "together": _CloudEndpointSpec(
        url="https://api.together.xyz/v1/models",
        override_envs=("TOGETHERAI_API_BASE", "TOGETHER_API_BASE"),
        allow_list_payload=True,
    ),
}


def _cloud_auth_for_provider(provider: str) -> tuple[str | None, dict[str, str]]:
    """Return ``(bearer_api_key, extra_headers)`` for a supported cloud provider."""

    from noah_code.credentials import provider_api_key

    if provider == "anthropic":
        key = provider_api_key("anthropic")
        if key:
            return None, {"x-api-key": key, "anthropic-version": _ANTHROPIC_API_VERSION}
        bearer = os.environ.get("ANTHROPIC_AUTH_TOKEN")
        if bearer:
            return bearer, {"anthropic-version": _ANTHROPIC_API_VERSION}
        return None, {}
    if provider == "gemini":
        key = provider_api_key("gemini") or os.environ.get("GOOGLE_API_KEY")
        if key:
            return None, {"x-goog-api-key": key}
        return None, {}
    key = provider_api_key(provider)
    return key, {}


def _format_cloud_description(
    metadata: Mapping[str, Any],
    *,
    ctx: int | None = None,
    display_name: str = "",
    model_id: str = "",
    source_label: str = "Reported by endpoint",
) -> str:
    curated_tag = metadata.get("_curated_tag") if isinstance(metadata, Mapping) else None
    effective_ctx = ctx or _positive_int(
        metadata.get("max_input_tokens") if isinstance(metadata, Mapping) else None
    )
    if isinstance(curated_tag, str) and curated_tag:
        parts = [curated_tag]
        if effective_ctx is not None:
            parts.append(f"{effective_ctx:,} input tokens")
        parts.append(source_label)
        return " · ".join(parts)
    parts = []
    if display_name and display_name != model_id:
        parts.append(display_name)
    if effective_ctx is not None:
        parts.append(f"{effective_ctx:,} input tokens")
    parts.append(source_label)
    if effective_ctx is None and not display_name:
        parts.append("tool support not checked")
    return " · ".join(parts)


async def discover_models(
    provider: str,
    *,
    base_url: str | None = None,
    api_key_env: str | None = None,
    timeout: float = 5.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> ModelDiscoveryResult:
    """Discover models without generating tokens or making a billable model call.

    Custom endpoints only receive the explicitly chosen environment credential;
    they never inherit an OpenAI key. Redirects never receive any credential.
    Cancelling setup cancels the HTTP request. Failures retain a manual path.
    """

    if not 0 < timeout <= 30:
        raise ValueError("discovery timeout must be greater than zero and at most 30 seconds")
    if provider == "antigravity":
        return ModelDiscoveryResult(
            (ModelInfo("auto", "Use the model selected in Antigravity CLI"),),
            "antigravity",
            "Google AI Account · agy acp --login · Antigravity manages tools and usage",
        )
    if provider == "codex":
        from noah_code.codex_account import codex_models
        from noah_code.codex_rpc import CodexError

        try:
            inventory = await codex_models(timeout=timeout)
        except (CodexError, OSError, TimeoutError):
            return ModelDiscoveryResult(
                (),
                "unavailable",
                "Codex models could not be loaded. Install or update the Codex CLI, connect "
                "your account, then retry or enter a Codex model ID manually.",
            )
        account_models = tuple(
            ModelInfo(item["model"], "Codex model catalog · account access depends on your plan")
            for item in inventory
            if _valid_model_id(item.get("model"))
        )
        return ModelDiscoveryResult(
            account_models,
            "codex",
            "Models reported by Codex; usage counts toward your account limits.",
        )

    import asyncio

    from noah_code.model_catalog import register_runtime_model_capabilities
    from noah_code.providers import (
        provider_preset,
        validate_api_key_env,
        validate_provider_base_url,
    )

    catalog = await asyncio.to_thread(catalog_models, provider)
    url: str | None = None
    api_key: str | None = None
    extra_headers: dict[str, str] = {}
    ollama = provider == "ollama"
    local_runtime = provider in _LOCAL_RUNTIME_MAP
    ollama_endpoint_root = ""
    list_key = "data"
    allow_list_payload = False
    max_bytes = _MAX_RESPONSE_BYTES
    max_models = _MAX_MODELS

    if provider == "custom":
        endpoint = validate_provider_base_url(base_url or "")
        selected_env = validate_api_key_env(api_key_env)
        api_key = os.environ.get(selected_env) if selected_env else None
        if selected_env and not api_key:
            return ModelDiscoveryResult(
                (),
                "unavailable",
                f"Set {selected_env} before connecting, or choose no authentication for a local endpoint.",
            )
        url = f"{endpoint}/models"
    elif ollama:
        endpoint = validate_provider_base_url(
            base_url or os.environ.get("OLLAMA_API_BASE") or "http://localhost:11434"
        )
        # Ollama API bases may be copied from an OpenAI-compatible /v1 URL.
        ollama_endpoint_root = endpoint.removesuffix("/v1")
        url = f"{ollama_endpoint_root}/api/tags"
        list_key = "models"
    elif local_runtime:
        _, env_var, default_url = _LOCAL_RUNTIME_MAP[provider]
        endpoint = validate_provider_base_url(base_url or os.environ.get(env_var) or default_url)
        selected_env = validate_api_key_env(api_key_env)
        api_key = os.environ.get(selected_env) if selected_env else None
        if selected_env and not api_key:
            return ModelDiscoveryResult(
                (),
                "unavailable",
                f"Set {selected_env} before connecting, or choose no authentication for a local endpoint.",
            )
        url = f"{endpoint}/models"
    elif provider in _CLOUD_ENDPOINTS:
        spec = _CLOUD_ENDPOINTS[provider]
        if base_url or any(os.environ.get(env_name) for env_name in spec.override_envs):
            if provider == "openai":
                override_msg = (
                    "A custom OpenAI endpoint is configured. Use Advanced provider setup "
                    "to discover it with its own credential."
                )
            else:
                label = provider_preset(provider).label
                override_msg = (
                    f"A custom {label} endpoint is configured. Showing the bundled catalog."
                )
            return ModelDiscoveryResult(catalog, "catalog", override_msg)
        api_key, extra_headers = _cloud_auth_for_provider(provider)
        if api_key or extra_headers:
            url = spec.url
            list_key = spec.list_key
            allow_list_payload = spec.allow_list_payload
            max_bytes = spec.max_bytes
            max_models = spec.max_models

    if url is None:
        message = (
            "Bundled catalog; account access has not been checked."
            if catalog
            else "Enter your provider's model or deployment ID manually."
        )
        return ModelDiscoveryResult(catalog, "catalog", message)

    httpx_mod = _httpx()
    started_at = time.monotonic()
    try:
        payload = await _fetch_inventory(
            url,
            api_key=api_key,
            timeout=timeout,
            transport=transport,
            max_bytes=max_bytes,
            extra_headers=extra_headers or None,
            allow_list_payload=allow_list_payload,
        )
        values = payload if isinstance(payload, list) else payload.get(list_key)
        if not isinstance(values, list):
            raise _DiscoveryError("The model-list endpoint returned an unexpected response.")

        is_cloud = provider in _CLOUD_ENDPOINTS
        bundled = _bundled_catalog() if is_cloud else {}
        prefix = provider_preset(provider).prefix if is_cloud else provider
        models: dict[str, ModelInfo] = {}
        ranks: dict[str, int] = {}
        ollama_probe_targets: list[tuple[str, str]] = []
        seen_ollama: set[str] = set()

        for item in values:
            if not isinstance(item, dict):
                continue
            if ollama:
                model_id = item.get("model") or item.get("name")
            elif provider == "gemini":
                raw_name = item.get("name")
                model_id = raw_name.removeprefix("models/") if isinstance(raw_name, str) else None
            else:
                model_id = item.get("id")
            if not _valid_model_id(model_id):
                continue

            if provider == "openrouter":
                if _is_noisy_non_coding_model(model_id):
                    continue
                arch = item.get("architecture")
                if isinstance(arch, dict):
                    modality = arch.get("modality")
                    if (
                        isinstance(modality, str)
                        and "->" in modality
                        and "text" not in modality.partition("->")[2].lower()
                    ):
                        continue
                supported_params = item.get("supported_parameters")
                if (
                    isinstance(supported_params, list)
                    and supported_params
                    and not model_id.startswith("openrouter/")
                ):
                    lowered_params = {str(param).lower() for param in supported_params}
                    if "tools" not in lowered_params and "tool_choice" not in lowered_params:
                        continue
                meta = bundled.get(f"openrouter/{model_id}")
                meta_dict = meta if isinstance(meta, dict) else {}
                raw_rank = meta_dict.get("_curated_rank")
                rank = (
                    int(raw_rank)
                    if isinstance(raw_rank, int)
                    else (250 if model_id.startswith(("anthropic/", "openai/")) else 5_000)
                )
                ctx = _positive_int(item.get("context_length")) or _positive_int(
                    meta_dict.get("max_input_tokens")
                )
                display_name = str(item.get("name") or "").strip()
                desc = _format_cloud_description(
                    meta_dict,
                    ctx=ctx,
                    display_name=display_name,
                    model_id=model_id,
                    source_label="Live on OpenRouter",
                )
                models[model_id] = ModelInfo(model_id, desc)
                ranks[model_id] = rank
                continue

            if is_cloud:
                if _is_noisy_non_coding_model(model_id):
                    continue
                if provider == "gemini":
                    methods = item.get("supportedGenerationMethods")
                    if isinstance(methods, list) and methods and "generateContent" not in methods:
                        continue
                elif provider == "groq":
                    if item.get("active") is False:
                        continue
                elif provider == "mistral":
                    caps_obj = item.get("capabilities")
                    if isinstance(caps_obj, dict) and (
                        caps_obj.get("completion_chat") is False
                        or caps_obj.get("function_calling") is False
                    ):
                        continue
                elif provider == "together":
                    item_type = item.get("type")
                    if isinstance(item_type, str) and item_type.lower() not in {"", "chat", "code"}:
                        continue

                raw_meta = bundled.get(f"{prefix}/{model_id}") or bundled.get(model_id)
                metadata = raw_meta if isinstance(raw_meta, dict) else {}
                if metadata.get("mode", "chat") not in _CHAT_MODES:
                    continue
                if (
                    provider != "openai"
                    and metadata.get("supports_function_calling") is False
                    and not (provider == "deepseek" and "reasoner" in model_id.lower())
                ):
                    continue
                raw_rank = metadata.get("_curated_rank")
                ranks[model_id] = int(raw_rank) if isinstance(raw_rank, int) else 10_000
                ctx = _extract_openai_compat_context(item)
                display_name = str(
                    item.get("display_name") or item.get("displayName") or ""
                ).strip()
                models[model_id] = ModelInfo(
                    model_id,
                    _format_cloud_description(
                        metadata,
                        ctx=ctx,
                        display_name=display_name,
                        model_id=model_id,
                    ),
                )
            elif ollama:
                ranks[model_id] = 10_000
                models[model_id] = ModelInfo(
                    model_id, "Installed in Ollama · tool support not checked"
                )
                if model_id not in seen_ollama:
                    seen_ollama.add(model_id)
                    version_token = str(item.get("digest") or item.get("modified_at") or "")
                    ollama_probe_targets.append((model_id, version_token))
            else:
                ranks[model_id] = 10_000
                ctx = _extract_openai_compat_context(item)
                if local_runtime:
                    label = _LOCAL_RUNTIME_MAP[provider][0]
                    if ctx is not None:
                        register_runtime_model_capabilities(
                            f"{provider}/{model_id}",
                            context_window=ctx,
                            supports_stream_options=False,
                        )
                        desc = f"{label} · {ctx:,} input tokens"
                    else:
                        desc = f"{label} · tool support not checked"
                else:
                    if ctx is not None:
                        register_runtime_model_capabilities(
                            model_id,
                            context_window=ctx,
                            supports_stream_options=False,
                        )
                        desc = f"Reported by endpoint · {ctx:,} input tokens"
                    else:
                        desc = "Reported by endpoint · tool support not checked"
                models[model_id] = ModelInfo(model_id, desc)

            if len(models) >= max_models:
                break

        if ollama and ollama_probe_targets:
            remaining = max(0.0, timeout - (time.monotonic() - started_at))
            show_timeout = min(remaining, 2.5)
            details_map = await _enrich_ollama_models(
                ollama_probe_targets,
                endpoint_root=ollama_endpoint_root,
                timeout=show_timeout,
                transport=transport,
            )
            for model_id, details in details_map.items():
                if model_id in models:
                    models[model_id] = ModelInfo(model_id, _format_ollama_description(details))

        if provider == "openrouter" and models and catalog:
            for cat_info in catalog:
                if cat_info.id not in models:
                    meta = bundled.get(f"openrouter/{cat_info.id}")
                    raw_rank = meta.get("_curated_rank") if isinstance(meta, dict) else None
                    ranks[cat_info.id] = int(raw_rank) if isinstance(raw_rank, int) else 9_000
                    models[cat_info.id] = cat_info

        ordered = sorted(models, key=lambda key: (ranks.get(key, 10_000), key))[:max_models]
        result = tuple(models[key] for key in ordered)
        message = "Live model list; tool support still depends on the model."
        if not result:
            message = (
                "No models were returned. Pull a model in Ollama or enter its ID manually."
                if ollama
                else "No models were returned; check account access or enter a model manually."
            )
        return ModelDiscoveryResult(result, "endpoint", message)
    except (TimeoutError, httpx_mod.TimeoutException):
        message = "Model discovery timed out; check the endpoint or enter a model manually."
    except httpx_mod.HTTPError:
        message = "Could not connect to the model-list endpoint; check its URL, TLS certificate, and running service."
    except _DiscoveryError as exc:
        message = str(exc)
    if catalog:
        message += " Showing the bundled catalog; account access is not checked."
    return ModelDiscoveryResult(catalog, "catalog" if catalog else "unavailable", message)
