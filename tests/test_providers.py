from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

from noah_code.providers import (
    DEFAULT_PROVIDER_MODELS,
    detect_ready_provider_default,
    format_providers,
    list_providers,
    model_setup_required,
    provider_info_for_model,
    resolve_provider_model,
    save_custom_openai_provider,
)


def test_model_setup_required_only_for_recognized_unconfigured_routes(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert model_setup_required("openai/gpt-test") is True
    monkeypatch.setenv("OPENAI_API_KEY", "configured")
    assert model_setup_required("openai/gpt-test") is False
    assert model_setup_required("custom-company-alias") is False
    assert model_setup_required("ollama/qwen") is False


def test_popular_provider_status_checks_presence_without_exposing_values(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("OPENAI_API_KEY", "super-secret-value")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)

    providers = {provider.key: provider for provider in list_providers("openai/test-model")}

    assert providers["openai"].configured is True
    assert providers["openai"].active is True
    assert providers["anthropic"].configured is False
    assert "super-secret-value" not in repr(providers)


def test_provider_status_recognizes_file_backed_credentials(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    from noah_code.credentials import store_provider_api_key

    store_provider_api_key("openrouter", "stored-secret")

    providers = {provider.key: provider for provider in list_providers()}
    assert providers["openrouter"].configured is True
    assert "stored-secret" not in repr(providers)


@pytest.mark.parametrize(
    ("provider", "model", "expected"),
    [
        ("openai", "example-model", "openai/example-model"),
        ("anthropic", "example-model", "anthropic/example-model"),
        ("openrouter", "anthropic/example-model", "openrouter/anthropic/example-model"),
        ("gemini", "example-model", "gemini/example-model"),
        ("ollama", "qwen", "ollama/qwen"),
        ("openai", "openai/already-prefixed", "openai/already-prefixed"),
    ],
)
def test_resolve_provider_model_uses_explicit_litellm_prefix(
    provider: str, model: str, expected: str
) -> None:
    assert resolve_provider_model(provider, model) == expected


def test_custom_openai_provider_saves_secret_free_nooa_alias(tmp_path: Path) -> None:
    home = tmp_path / "home"
    config_path = home / ".config" / "nooa" / "llm_config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("metadata:\n  owner: team\nmodels:\n  existing:\n    model_name: openai/old\n")

    path = save_custom_openai_provider(
        "company-llm",
        "internal-model",
        "https://llm.example.com/v1/",
        "COMPANY_LLM_API_KEY",
        home=home,
    )

    document = yaml.safe_load(path.read_text())
    assert document["metadata"] == {"owner": "team"}
    assert document["models"]["existing"]["model_name"] == "openai/old"
    assert document["models"]["company-llm"] == {
        "model_name": "openai/internal-model",
        "api_base": "https://llm.example.com/v1",
        "client_type": "completion",
        "drop_params": True,
        "api_key_env": "COMPANY_LLM_API_KEY",
    }
    assert "secret" not in path.read_text().lower()
    assert path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError, match="already exists"):
        save_custom_openai_provider(
            "company-llm",
            "another",
            "https://llm.example.com/v1",
            "COMPANY_LLM_API_KEY",
            home=home,
        )


@pytest.mark.parametrize("url", [
    "llm.example.com/v1", "file:///tmp/llm", "", "https://host:bad/v1",
    "https://user:secret@host/v1", "https://host/v1?key=secret",
    "https://host/v1#secret", "https://ho st/v1", "https://host:99999/v1",
])
def test_custom_openai_provider_rejects_invalid_base_url(tmp_path: Path, url: str) -> None:
    with pytest.raises(ValueError, match="base URL"):
        save_custom_openai_provider(
            "gateway",
            "model",
            url,
            "GATEWAY_API_KEY",
            home=tmp_path / "home",
        )


def test_custom_no_auth_alias_is_marked_to_prevent_openai_key_fallback(tmp_path: Path) -> None:
    path = save_custom_openai_provider(
        "local-llm",
        "local-model",
        "http://localhost:8000/v1",
        None,
        home=tmp_path / "home",
    )

    entry = yaml.safe_load(path.read_text())["models"]["local-llm"]
    assert entry["noah_no_auth"] is True
    assert "api_key_env" not in entry


def test_model_setup_required_makes_zero_subprocess_calls_for_non_codex(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    def forbid_subprocess(*_args, **_kwargs):
        raise AssertionError("subprocess.run must not be called for non-codex models")

    monkeypatch.setattr(subprocess, "run", forbid_subprocess)
    monkeypatch.setattr(
        "noah_code.codex_account.codex_account_ready",
        lambda: (_ for _ in ()).throw(AssertionError("codex_account_ready must not be called")),
    )

    assert model_setup_required("openai/gpt-5.3-codex") is True
    assert model_setup_required("anthropic/claude-sonnet-5-5") is True
    assert model_setup_required("gemini/gemini-4-hydrogen") is True
    assert model_setup_required("openrouter/anthropic/claude-sonnet-5.5") is True
    assert model_setup_required("ollama/qwen3:8b") is False
    assert model_setup_required("custom-alias") is False

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert model_setup_required("openai/gpt-5.3-codex") is False
    info = provider_info_for_model("openai/gpt-5.3-codex")
    assert info is not None
    assert info.key == "openai"
    assert info.active is True
    assert info.configured is True
    assert provider_info_for_model("claude-sonnet-5-5") is not None
    assert provider_info_for_model("unknown-alias") is None


def test_list_providers_reads_auth_json_once(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setattr("noah_code.codex_account.codex_account_ready", lambda: False)

    from noah_code import credentials

    credentials.store_provider_api_key("openrouter", "router-secret")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    reads = 0
    real_read = credentials._read_auth_file

    def counted_read(path: Path):
        nonlocal reads
        reads += 1
        return real_read(path)

    monkeypatch.setattr(credentials, "_read_auth_file", counted_read)

    providers = {p.key: p for p in list_providers("openrouter/anthropic/claude-sonnet-5.5")}
    assert reads == 1
    assert providers["openrouter"].configured is True
    assert providers["openrouter"].active is True
    assert providers["anthropic"].configured is False


def test_ollama_configured_honesty_preserves_frictionless_setup(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("OLLAMA_API_BASE", raising=False)
    monkeypatch.setattr("noah_code.codex_account.codex_account_ready", lambda: False)
    monkeypatch.setattr("noah_code.providers.shutil.which", lambda _name: None)

    providers = {p.key: p for p in list_providers()}
    assert providers["ollama"].configured is False
    assert model_setup_required("ollama/qwen3:8b") is False
    assert "Ollama (local)  [not detected]" in format_providers()

    monkeypatch.setenv("OLLAMA_API_BASE", "http://127.0.0.1:11434")
    providers_with_base = {p.key: p for p in list_providers()}
    assert providers_with_base["ollama"].configured is True

    monkeypatch.delenv("OLLAMA_API_BASE", raising=False)
    monkeypatch.setattr(
        "noah_code.providers.shutil.which",
        lambda name: "/usr/local/bin/ollama" if name == "ollama" else None,
    )
    providers_with_bin = {p.key: p for p in list_providers()}
    assert providers_with_bin["ollama"].configured is True


def test_detect_ready_provider_default_priority_and_sources(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    for name in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "DEEPSEEK_API_KEY",
        "XAI_API_KEY",
        "MISTRAL_API_KEY",
        "GROQ_API_KEY",
        "TOGETHERAI_API_KEY",
        "PERPLEXITYAI_API_KEY",
        "OLLAMA_API_BASE",
    ):
        monkeypatch.delenv(name, raising=False)

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("no subprocesses allowed")),
    )
    # Local ollama binary alone must NOT trigger auto-default unless OLLAMA_API_BASE is set.
    monkeypatch.setattr(
        "noah_code.providers.shutil.which",
        lambda name: "/opt/homebrew/bin/ollama" if name == "ollama" else None,
    )
    assert detect_ready_provider_default() is None

    monkeypatch.setenv("OLLAMA_API_BASE", "http://localhost:11434")
    assert detect_ready_provider_default() == (
        "ollama",
        DEFAULT_PROVIDER_MODELS["ollama"],
        "OLLAMA_API_BASE",
    )

    # Higher-priority cloud providers beat Ollama and each other in exact priority order.
    ladder = [
        ("PERPLEXITYAI_API_KEY", "perplexity"),
        ("TOGETHERAI_API_KEY", "together"),
        ("GROQ_API_KEY", "groq"),
        ("MISTRAL_API_KEY", "mistral"),
        ("XAI_API_KEY", "xai"),
        ("DEEPSEEK_API_KEY", "deepseek"),
        ("GOOGLE_API_KEY", "gemini"),
        ("OPENROUTER_API_KEY", "openrouter"),
        ("OPENAI_API_KEY", "openai"),
        ("ANTHROPIC_API_KEY", "anthropic"),
    ]
    for env_name, expected_key in ladder:
        monkeypatch.setenv(env_name, "test-key")
        assert detect_ready_provider_default() == (
            expected_key,
            DEFAULT_PROVIDER_MODELS[expected_key],
            env_name,
        )

    # Clear env vars and verify single-read auth.json detection respects priority.
    for env_name, _ in ladder:
        monkeypatch.delenv(env_name, raising=False)
    monkeypatch.delenv("OLLAMA_API_BASE", raising=False)

    from noah_code import credentials

    credentials.store_provider_api_key("deepseek", "ds-key")
    credentials.store_provider_api_key("openrouter", "or-key")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    reads = 0
    real_read = credentials._read_auth_file

    def counted_read(path: Path):
        nonlocal reads
        reads += 1
        return real_read(path)

    monkeypatch.setattr(credentials, "_read_auth_file", counted_read)
    assert detect_ready_provider_default() == (
        "openrouter",
        DEFAULT_PROVIDER_MODELS["openrouter"],
        "auth.json",
    )
    assert reads == 1
