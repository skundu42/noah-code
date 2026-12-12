"""Secure bring-your-own-provider configuration for Noah Code."""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True)
class ProviderPreset:
    key: str
    label: str
    prefix: str
    credential_groups: tuple[tuple[str, ...], ...]
    description: str
    model_hint: str

    @property
    def api_key_env(self) -> str | None:
        """Return the canonical API-key variable for interactive setup."""

        for group in self.credential_groups:
            for name in group:
                if name.endswith(("API_KEY", "AUTH_TOKEN")):
                    return name
        return None


@dataclass(frozen=True)
class ProviderInfo:
    key: str
    label: str
    description: str
    model_hint: str
    configured: bool
    credential_hint: str
    active: bool


PROVIDER_PRESETS: tuple[ProviderPreset, ...] = (
    ProviderPreset(
        "codex",
        "Codex / ChatGPT account",
        "codex",
        (),
        "Sign in with your ChatGPT account through the Codex CLI; no API key needed",
        "codex/MODEL_NAME",
    ),
    ProviderPreset(
        "antigravity",
        "Google AI Account",
        "antigravity",
        (),
        "Antigravity agent via ACP · sign in with agy acp --login",
        "antigravity/auto",
    ),
    ProviderPreset(
        "openai",
        "OpenAI",
        "openai",
        (("OPENAI_API_KEY",),),
        "OpenAI API models",
        "openai/MODEL_NAME",
    ),
    ProviderPreset(
        "anthropic",
        "Anthropic Claude",
        "anthropic",
        (("ANTHROPIC_API_KEY",), ("ANTHROPIC_AUTH_TOKEN",)),
        "Claude API models",
        "anthropic/MODEL_NAME",
    ),
    ProviderPreset(
        "openrouter",
        "OpenRouter",
        "openrouter",
        (("OPENROUTER_API_KEY",),),
        "One API for models from many providers",
        "openrouter/PROVIDER/MODEL",
    ),
    ProviderPreset(
        "gemini",
        "Google Gemini",
        "gemini",
        (("GEMINI_API_KEY",), ("GOOGLE_API_KEY",)),
        "Google Gemini API models",
        "gemini/MODEL_NAME",
    ),
    ProviderPreset(
        "groq",
        "Groq",
        "groq",
        (("GROQ_API_KEY",),),
        "Low-latency hosted models",
        "groq/MODEL_NAME",
    ),
    ProviderPreset(
        "mistral",
        "Mistral AI",
        "mistral",
        (("MISTRAL_API_KEY",),),
        "Mistral hosted models",
        "mistral/MODEL_NAME",
    ),
    ProviderPreset(
        "xai",
        "xAI",
        "xai",
        (("XAI_API_KEY",),),
        "xAI hosted models",
        "xai/MODEL_NAME",
    ),
    ProviderPreset(
        "deepseek",
        "DeepSeek",
        "deepseek",
        (("DEEPSEEK_API_KEY",),),
        "DeepSeek hosted models",
        "deepseek/MODEL_NAME",
    ),
    ProviderPreset(
        "together",
        "Together AI",
        "together_ai",
        (("TOGETHERAI_API_KEY",),),
        "Hosted open and proprietary models",
        "together_ai/MODEL_NAME",
    ),
    ProviderPreset(
        "perplexity",
        "Perplexity",
        "perplexity",
        (("PERPLEXITYAI_API_KEY",),),
        "Perplexity online models",
        "perplexity/MODEL_NAME",
    ),
    ProviderPreset(
        "azure",
        "Azure OpenAI",
        "azure",
        (("AZURE_API_BASE", "AZURE_API_VERSION", "AZURE_API_KEY"),),
        "Azure-hosted OpenAI deployments",
        "azure/DEPLOYMENT_NAME",
    ),
    ProviderPreset(
        "bedrock",
        "Amazon Bedrock",
        "bedrock",
        (
            ("AWS_PROFILE",),
            ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
            ("AWS_WEB_IDENTITY_TOKEN_FILE", "AWS_ROLE_ARN"),
        ),
        "AWS Bedrock models using the standard AWS credential chain",
        "bedrock/MODEL_ID",
    ),
    ProviderPreset(
        "ollama",
        "Ollama (local)",
        "ollama",
        (),
        "Local models; OLLAMA_API_BASE optionally changes the endpoint",
        "ollama/MODEL_NAME",
    ),
)


AUTO_DETECT_PROVIDER_PRIORITY: tuple[str, ...] = (
    "anthropic",
    "openai",
    "openrouter",
    "gemini",
    "deepseek",
    "xai",
    "mistral",
    "groq",
    "together",
    "perplexity",
)

DEFAULT_PROVIDER_MODELS: dict[str, str] = {
    "anthropic": "anthropic/claude-sonnet-5-5",
    "openai": "openai/gpt-5.3-codex",
    "openrouter": "openrouter/openrouter/auto-code",
    "gemini": "gemini/gemini-4-hydrogen",
    "deepseek": "deepseek/deepseek-v4.1-flash",
    "xai": "xai/grok-build-0.1",
    "mistral": "mistral/devstral-2512",
    "groq": "groq/moonshotai/kimi-k2-instruct-0905",
    "together": "together_ai/Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8",
    "perplexity": "perplexity/sonar-pro",
    "ollama": "ollama/qwen3-coder",
}


def provider_preset(key: str) -> ProviderPreset:
    normalized = key.strip().lower()
    for preset in PROVIDER_PRESETS:
        if preset.key == normalized:
            return preset
    raise KeyError(f"unknown provider: {key}")


def resolve_provider_model(provider: str, model: str) -> str:
    """Return an explicit LiteLLM routing string for a provider/model pair."""

    from noah_code.model_catalog import OPENROUTER_NATIVE_ROUTERS

    preset = provider_preset(provider)
    selected = model.strip()
    if not selected or any(character.isspace() for character in selected):
        raise ValueError("model must be a non-empty name without whitespace")
    prefix = f"{preset.prefix}/"
    if provider == "antigravity" and selected not in {"auto", "antigravity/auto"}:
        raise ValueError("Use antigravity/auto and choose your model in Antigravity CLI")
    if selected == prefix:
        raise ValueError("model must include a name after the provider prefix")
    if preset.key == "openrouter" and selected in OPENROUTER_NATIVE_ROUTERS:
        return f"{prefix}{selected}"
    return selected if selected.startswith(prefix) else f"{prefix}{selected}"


def _preset_for_model(model: str) -> ProviderPreset | None:
    selected = model.strip().lower()
    if not selected:
        return None
    for preset in PROVIDER_PRESETS:
        if selected.startswith(f"{preset.prefix}/"):
            return preset
    if selected.startswith("ollama_chat/"):
        return provider_preset("ollama")
    if selected.startswith(("gpt-", "chatgpt-", "o1-", "o3-", "o4-")):
        return provider_preset("openai")
    if selected.startswith("claude-"):
        return provider_preset("anthropic")
    return None


def _ready_env_source(preset: ProviderPreset) -> str | None:
    for group in preset.credential_groups:
        if all(os.environ.get(name, "").strip() for name in group):
            return " + ".join(group)
    return None


def _credentials_ready(
    preset: ProviderPreset,
    *,
    stored_providers: set[str] | frozenset[str] | None = None,
) -> bool:
    if preset.key == "antigravity":
        return shutil.which("agy") is not None
    if preset.key == "codex":
        from noah_code.codex_account import codex_account_ready

        return codex_account_ready()
    if preset.key == "ollama":
        return shutil.which("ollama") is not None or bool(
            os.environ.get("OLLAMA_API_BASE", "").strip()
        )
    if not preset.credential_groups:
        return True
    if _ready_env_source(preset) is not None:
        return True
    if preset.api_key_env is None:
        return False
    if stored_providers is not None:
        return preset.key in stored_providers
    from noah_code.credentials import has_provider_auth

    return has_provider_auth(preset.key)


def _credential_hint(preset: ProviderPreset) -> str:
    if preset.key == "codex":
        return "ChatGPT account sign-in managed by Codex · noah providers login codex"
    if preset.key == "antigravity":
        return "CLI detected separately from Google sign-in · noah providers login antigravity"
    if not preset.credential_groups:
        return "No API key required"
    alternatives = [" + ".join(group) for group in preset.credential_groups]
    return " or ".join(alternatives)


def _provider_info(
    preset: ProviderPreset,
    *,
    active: bool,
    stored_providers: set[str] | frozenset[str] | None = None,
) -> ProviderInfo:
    return ProviderInfo(
        key=preset.key,
        label=preset.label,
        description=preset.description,
        model_hint=preset.model_hint,
        configured=_credentials_ready(preset, stored_providers=stored_providers),
        credential_hint=_credential_hint(preset),
        active=active,
    )


def provider_info_for_model(
    model: str,
    *,
    stored_providers: set[str] | frozenset[str] | None = None,
) -> ProviderInfo | None:
    """Return provider readiness for only the preset matching ``model``."""

    preset = _preset_for_model(model)
    if preset is None:
        return None
    return _provider_info(preset, active=True, stored_providers=stored_providers)


def list_providers(active_model: str = "") -> list[ProviderInfo]:
    """Return provider readiness without reading or exposing secret values."""

    from noah_code.credentials import read_stored_providers

    stored_providers = read_stored_providers()
    active_preset = _preset_for_model(active_model)
    active_key = active_preset.key if active_preset is not None else None
    return [
        _provider_info(
            preset,
            active=(preset.key == active_key),
            stored_providers=stored_providers,
        )
        for preset in PROVIDER_PRESETS
    ]


def model_setup_required(model: str) -> bool:
    """Return whether a recognized model route is missing its credentials."""

    preset = _preset_for_model(model)
    if preset is None or preset.key == "ollama":
        return False
    return not _credentials_ready(preset)


def ready_providers_from_env_and_auth(
    *,
    stored_providers: set[str] | frozenset[str] | None = None,
) -> list[tuple[str, str]]:
    """List ready providers purely from env vars and one auth.json read (0 subprocesses)."""

    if stored_providers is None:
        from noah_code.credentials import read_stored_providers

        stored: set[str] | frozenset[str] = read_stored_providers()
    else:
        stored = stored_providers

    ordered_keys = (*AUTO_DETECT_PROVIDER_PRIORITY, "azure", "bedrock")
    ready: list[tuple[str, str]] = []
    for key in ordered_keys:
        preset = provider_preset(key)
        env_source = _ready_env_source(preset)
        if env_source is not None:
            ready.append((preset.key, env_source))
        elif preset.api_key_env is not None and preset.key in stored:
            ready.append((preset.key, "auth.json"))
    if os.environ.get("OLLAMA_API_BASE", "").strip():
        ready.append(("ollama", "OLLAMA_API_BASE"))
    return ready


def detect_ready_provider_default(
    *,
    stored_providers: set[str] | frozenset[str] | None = None,
) -> tuple[str, str, str] | None:
    """Return ``(provider_key, default_model_route, source_label)`` from env + auth.json.

    Makes zero subprocess calls and zero network requests, and reads ``auth.json``
    at most once. Omits ``ollama`` unless ``OLLAMA_API_BASE`` is explicitly set.
    """

    cached_stored: set[str] | frozenset[str] | None = stored_providers
    for key in AUTO_DETECT_PROVIDER_PRIORITY:
        preset = provider_preset(key)
        env_source = _ready_env_source(preset)
        if env_source is not None:
            return (preset.key, DEFAULT_PROVIDER_MODELS[preset.key], env_source)
        if cached_stored is None:
            from noah_code.credentials import read_stored_providers

            cached_stored = read_stored_providers()
        if preset.api_key_env is not None and preset.key in cached_stored:
            return (preset.key, DEFAULT_PROVIDER_MODELS[preset.key], "auth.json")
    if os.environ.get("OLLAMA_API_BASE", "").strip():
        return ("ollama", DEFAULT_PROVIDER_MODELS["ollama"], "OLLAMA_API_BASE")
    return None


def provider_status(info: ProviderInfo) -> str:
    """Describe local readiness without claiming a verified Google login."""

    if info.active:
        return "active"
    if info.key == "antigravity":
        return "CLI detected" if info.configured else "agy needed"
    if info.configured:
        return "ready"
    return {"codex": "sign-in needed", "ollama": "not detected"}.get(info.key, "key missing")


def format_providers(active_model: str = "") -> str:
    lines = [
        "Model providers",
        "API keys are read from the environment or ~/.local/share/noah-code/auth.json; values "
        "are never saved in Noah config or session files.",
    ]
    for info in list_providers(active_model):
        state = provider_status(info)
        lines.extend(
            [
                "",
                f"  {info.label}  [{state}]",
                f"    {info.model_hint}",
                f"    credentials: {info.credential_hint}",
            ]
        )
    lines.extend(
        [
            "",
            "Custom OpenAI-compatible endpoint:",
            "  noah providers add custom --alias NAME --model MODEL --base-url URL "
            "--api-key-env ENV_VAR",
        ]
    )
    return "\n".join(lines)


def nooa_model_config_path(*, home: Path | None = None) -> Path:
    from pathlib import Path

    return (home or Path.home()).expanduser() / ".config" / "nooa" / "llm_config.yaml"


def _validate_alias(alias: str) -> str:
    selected = alias.strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", selected):
        raise ValueError("alias must use letters, numbers, '.', '_' or '-'")
    return selected


def validate_provider_base_url(base_url: str) -> str:
    """Validate an endpoint without allowing credentials in persisted URLs."""

    from urllib.parse import urlparse

    selected = base_url.strip().rstrip("/")
    if any(character.isspace() or ord(character) < 32 for character in selected):
        raise ValueError("base URL must not contain whitespace or control characters")
    try:
        parsed = urlparse(selected)
        valid = parsed.scheme in {"http", "https"} and bool(parsed.hostname)
        # Accessing port validates malformed and out-of-range port numbers.
        _ = parsed.port
    except ValueError as exc:
        raise ValueError("base URL must be an absolute http:// or https:// URL") from exc
    if not valid:
        raise ValueError("base URL must be an absolute http:// or https:// URL")
    if parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
        raise ValueError("base URL must not include credentials, a query, or a fragment; use an API key environment variable")
    return selected


def validate_api_key_env(api_key_env: str | None) -> str | None:
    selected = (api_key_env or "").strip()
    if selected and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", selected):
        raise ValueError("API key environment variable has an invalid name")
    return selected or None


def save_custom_openai_provider(
    alias: str,
    model: str,
    base_url: str,
    api_key_env: str | None,
    *,
    home: Path | None = None,
    client_type: str = "completion",
) -> Path:
    """Save a secret-free NOOA alias for an OpenAI-compatible endpoint."""

    import tempfile
    from pathlib import Path

    import yaml

    selected_alias = _validate_alias(alias)
    selected_model = model.strip()
    if not selected_model or any(character.isspace() for character in selected_model):
        raise ValueError("model must be a non-empty name without whitespace")
    model_name = (
        selected_model if selected_model.startswith("openai/") else f"openai/{selected_model}"
    )
    selected_url = validate_provider_base_url(base_url)
    selected_env = validate_api_key_env(api_key_env)
    if client_type not in {"completion", "responses"}:
        raise ValueError("client type must be completion or responses")

    path = nooa_model_config_path(home=home)
    document: dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = yaml.safe_load(path.read_text()) or {}
        except yaml.YAMLError as exc:
            raise ValueError(f"cannot parse existing model config: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ValueError("existing model config must contain a YAML mapping")
        document = loaded
    models = document.setdefault("models", {})
    if not isinstance(models, dict):
        raise ValueError("existing model config 'models' value must be a mapping")
    if selected_alias in models:
        raise FileExistsError(f"model alias already exists: {selected_alias}")
    entry: dict[str, Any] = {
        "model_name": model_name,
        "api_base": selected_url,
        "client_type": client_type,
        "drop_params": True,
    }
    if selected_env:
        entry["api_key_env"] = selected_env
    else:
        entry["noah_no_auth"] = True
    models[selected_alias] = entry

    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, temporary_name = tempfile.mkstemp(prefix=".llm-config-", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w") as stream:
            yaml.safe_dump(document, stream, sort_keys=False, allow_unicode=True)
        temporary.chmod(0o600)
        temporary.replace(path)
        path.chmod(0o600)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return path
