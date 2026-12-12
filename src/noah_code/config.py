"""Layered configuration for Noah Code."""

from __future__ import annotations

import math
import os
import tempfile
import tomllib
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import tomlkit
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from tomlkit.exceptions import TOMLKitError

from noah_code.permission_modes import PermissionMode, permission_mode_flags
from noah_code.themes import AUTO_THEME_NAME, ThemeName, get_theme


class ConfigError(Exception):
    """Configuration could not be parsed or validated."""


PermissionAction = Literal["allow", "ask", "deny"]
ReasoningEffort = Literal["default", "none", "minimal", "low", "medium", "high", "xhigh"]
REASONING_EFFORTS: tuple[ReasoningEffort, ...] = (
    "default",
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
)


class PermissionRule(BaseModel):
    """Ordered permission rule; last match wins."""

    model_config = ConfigDict(extra="forbid")

    category: str = "*"
    pattern: str = "*"
    action: PermissionAction = "ask"
    reason: str = ""


class TracingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    jsonl_enabled: bool = True
    jsonl_dir: str | None = None
    otlp_endpoint: str | None = None
    logs_enabled: bool = True
    metrics_enabled: bool = True
    capture_content: bool = False
    max_span_attributes: int = Field(default=256, ge=32, le=4096)
    max_attribute_length: int = Field(default=4096, ge=256, le=1_000_000)
    metric_export_interval_millis: int = Field(default=30_000, ge=1000, le=300_000)
    export_timeout_millis: int = Field(default=5000, ge=100, le=60_000)

    @field_validator("otlp_endpoint")
    @classmethod
    def _validate_otlp_endpoint(cls, value: str | None) -> str | None:
        if value is None:
            return None
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("must be an absolute HTTP(S) URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("must not contain credentials, a query, or a fragment")
        if parsed.scheme == "http" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("must use HTTPS unless the collector is on loopback")
        return value.rstrip("/")


class SummarizationPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy: Literal["token_budget", "none"] = "token_budget"
    max_tokens: int | None = None
    trigger_ratio: float = Field(default=0.35, gt=0.05, lt=0.95)
    preserve_recent: int = Field(default=6, ge=2, le=50)
    target_chars: int = Field(default=2500, ge=500, le=20_000)


class EfficiencyConfig(BaseModel):
    """Token and latency controls for the coding agent."""

    model_config = ConfigDict(extra="forbid")

    profile: Literal["fast", "balanced", "deep"] = "fast"
    strategy: Literal["lean", "standard"] = "lean"
    deterministic_titles: bool = True
    memory_distillation: Literal["off", "heuristic", "always"] = "heuristic"
    lazy_mcp: bool = True
    incremental_reads: bool = True
    semantic_context: bool = True
    adaptive_routing: bool = True
    adaptive_reasoning: bool = True
    predictive_pruning: bool = True
    context_token_budget: int = Field(default=64_000, ge=4000, le=1_000_000)
    max_output_lines: int = Field(default=250, ge=20, le=5000)
    max_search_results: int = Field(default=100, ge=10, le=1000)
    max_file_results: int = Field(default=500, ge=50, le=5000)
    tool_output_retention_hours: int = Field(default=24, ge=1, le=24 * 30)
    subagent_result_max_chars: int = Field(default=4000, ge=500, le=100_000)
    max_concurrent_subagents: int = Field(default=3, ge=1, le=8)


class RetryConfig(BaseModel):
    """Provider retry and failover policy for transient model failures."""

    model_config = ConfigDict(extra="forbid")

    max_attempts: int = Field(default=5, ge=1, le=12)
    base_delay_seconds: float = Field(default=0.5, ge=0.0, le=30.0)
    max_delay_seconds: float = Field(default=20.0, ge=0.1, le=300.0)
    jitter_ratio: float = Field(default=0.2, ge=0.0, le=1.0)
    request_timeout_seconds: float = Field(default=180.0, gt=1.0, le=3600.0)
    fallback_models: list[str] = Field(default_factory=list)


class ReliabilityConfig(BaseModel):
    """Durability and unattended-operation limits."""

    model_config = ConfigDict(extra="forbid")

    auto_resume_interrupted_runs: bool = True
    interaction_timeout_seconds: float = Field(default=86_400.0, gt=1.0, le=604_800.0)
    artifact_max_bytes: int = Field(default=2_000_000_000, ge=1_000_000)
    session_max_bytes: int = Field(default=5_000_000_000, ge=10_000_000)
    max_runtime_events: int = Field(default=20_000, ge=1000, le=1_000_000)
    workspace_lease: bool = True
    retries: RetryConfig = Field(default_factory=RetryConfig)


class UIConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    theme: ThemeName = "atom-one-dark"
    animations: bool = True
    show_reasoning: bool = False
    markdown: bool = True
    frontend: Literal["tui", "console"] = "tui"
    favorite_models: list[str] = Field(default_factory=list)
    recent_models: list[str] = Field(default_factory=list)
    keybinds: dict[str, str | None] = Field(default_factory=dict)


class UpdateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    check_enabled: bool = True
    auto_install: bool = False
    interval_hours: int = Field(default=24, ge=1, le=24 * 30)
    check_timeout_seconds: float = Field(default=3.0, gt=0, le=30)


UpdatesConfig = UpdateConfig


class DaemonConfig(BaseModel):
    """Settings for the on-demand local background daemon."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    idle_timeout_seconds: float = Field(
        default=1200.0, ge=0.0, le=604_800.0, allow_inf_nan=False
    )
    max_sessions: int = Field(default=16, ge=1, le=64)
    history_limit: int = Field(default=4096, ge=1, le=10_000)


class LSPConfig(BaseModel):
    """Lazy local language-server settings."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    timeout_seconds: float = Field(default=5.0, gt=0, le=30)
    max_symbols: int = Field(default=300, ge=20, le=5000)
    servers: dict[str, list[str]] = Field(default_factory=dict)
    post_edit_diagnostics: bool = True
    post_edit_timeout_seconds: float = Field(default=1.5, gt=0, le=15.0)
    use_project_binaries: bool = True
    max_clients: int = Field(default=12, ge=1, le=64)
    disabled_languages: list[str] = Field(default_factory=list)


class ProcessConfig(BaseModel):
    """Bounds for background commands owned by one Noah session."""

    model_config = ConfigDict(extra="forbid")

    max_jobs: int = Field(default=8, ge=1, le=32)
    max_runtime_seconds: float = Field(default=86_400.0, gt=1, le=604_800)
    max_buffer_chars: int = Field(default=64_000, ge=4000, le=2_000_000)
    stop_grace_seconds: float = Field(default=2.0, gt=0, le=30)


class SamplingConfig(BaseModel):
    """Deterministic sampling controls forwarded to the provider client."""

    model_config = ConfigDict(extra="forbid")

    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    seed: int | None = Field(default=None, ge=0)

    def overrides(self) -> dict[str, Any]:
        return {
            k: v for k in ("temperature", "top_p", "seed") if (v := getattr(self, k)) is not None
        }


class BudgetConfig(BaseModel):
    """Hard session caps; the first breach cancels the turn and exits."""

    model_config = ConfigDict(extra="forbid")

    max_tokens: int | None = Field(default=None, ge=1)
    max_cost_usd: float | None = Field(default=None, gt=0.0)
    max_seconds: float | None = Field(default=None, gt=0.0)


class HookSpec(BaseModel):
    """One shell hook bound to tool names via a glob pattern."""

    model_config = ConfigDict(extra="forbid")

    match: str = "*"
    command: str
    timeout_seconds: float = Field(default=10.0, gt=0.0, le=600.0)


class HooksConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pre_tool: list[HookSpec] = Field(default_factory=list)
    post_tool: list[HookSpec] = Field(default_factory=list)
    lifecycle: list[HookSpec] = Field(default_factory=list)


class CheckpointConfig(BaseModel):
    """Automatic git worktree snapshots captured at turn boundaries."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    max_per_session: int = Field(default=50, ge=1, le=500)
    capture_before_mutation: bool = True


class NoahCodeConfig(BaseModel):
    """Resolved configuration for a noah-code run."""

    model_config = ConfigDict(extra="forbid")

    model: str = "gpt-4o-mini"
    reasoning_effort: ReasoningEffort = "default"
    lightweight_model: str | None = None
    max_iterations: int | None = 40
    cell_timeout: float = 120.0
    command_timeout: float = 60.0
    summarization: SummarizationPolicy = Field(default_factory=SummarizationPolicy)
    tracing: TracingConfig = Field(default_factory=TracingConfig)
    session_dir: Path = Field(
        default_factory=lambda: Path.home() / ".local" / "share" / "noah-code" / "sessions"
    )
    permission_rules: list[PermissionRule] = Field(default_factory=list)
    auto_approve: bool = True
    yolo: bool = False
    enabled_skills: list[str] = Field(default_factory=list)
    mcp: dict[str, Any] = Field(default_factory=dict)
    ui: UIConfig = Field(default_factory=UIConfig)
    keybinds: dict[str, str | None] = Field(default_factory=dict)
    updates: UpdateConfig = Field(default_factory=UpdateConfig)
    daemon: DaemonConfig = Field(default_factory=DaemonConfig)
    lsp: LSPConfig = Field(default_factory=LSPConfig)
    processes: ProcessConfig = Field(default_factory=ProcessConfig)
    efficiency: EfficiencyConfig = Field(default_factory=EfficiencyConfig)
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    hooks: HooksConfig = Field(default_factory=HooksConfig)
    checkpoints: CheckpointConfig = Field(default_factory=CheckpointConfig)
    reliability: ReliabilityConfig = Field(default_factory=ReliabilityConfig)
    mode: Literal["build", "plan"] = "build"
    max_file_bytes: int = 512_000
    max_output_chars: int = Field(default=16_000, ge=1000, le=1_000_000)
    undo_blob_limit: int = 2_000_000
    unsafe_inprocess_code_execution: bool = False

    @field_validator("session_dir", mode="before")
    @classmethod
    def _coerce_path(cls, value: Any) -> Path:
        return (
            Path(value).expanduser()
            if value is not None
            else Path.home() / ".local/share/noah-code/sessions"
        )


DEFAULT_PERMISSION_RULES: list[PermissionRule] = [
    PermissionRule(category="read", pattern="*", action="allow", reason="reads allowed"),
    PermissionRule(
        category="read",
        pattern="**/.env",
        action="deny",
        reason="secret env files denied",
    ),
    PermissionRule(
        category="read",
        pattern="**/.mcp.json",
        action="deny",
        reason="MCP secret config denied",
    ),
    PermissionRule(
        category="read",
        pattern="**/auth.json",
        action="deny",
        reason="auth credential store denied",
    ),
    PermissionRule(
        category="read",
        pattern="**/.noah-code/mcp.json",
        action="deny",
        reason="MCP secret config denied",
    ),
    PermissionRule(
        category="read",
        pattern="**/noah-code/mcp.json",
        action="deny",
        reason="MCP secret config denied",
    ),
    PermissionRule(
        category="read",
        pattern="**/.env.*",
        action="deny",
        reason="secret env files denied",
    ),
    PermissionRule(
        category="read",
        pattern="**/.env.example",
        action="allow",
        reason="example env files are safe",
    ),
    PermissionRule(
        category="read",
        pattern="**/*.pem",
        action="deny",
        reason="private keys denied",
    ),
    PermissionRule(
        category="read",
        pattern="**/*id_rsa*",
        action="deny",
        reason="private keys denied",
    ),
    PermissionRule(
        category="read",
        pattern="**/.git/**",
        action="deny",
        reason=".git internals denied",
    ),
    PermissionRule(
        category="read",
        pattern="**/noah-code/**/*.db",
        action="deny",
        reason="session databases denied",
    ),
    PermissionRule(
        category="edit",
        pattern="*",
        action="allow",
        reason="workspace edits are allowed in build mode",
    ),
    PermissionRule(
        category="bash",
        pattern="*",
        action="ask",
        reason="non-read-only shell commands require approval",
    ),
    PermissionRule(
        category="bash",
        pattern="git push*",
        action="deny",
        reason="push denied by default",
    ),
    PermissionRule(
        category="bash",
        pattern="git clean*",
        action="deny",
        reason="destructive git clean denied",
    ),
    PermissionRule(
        category="bash",
        pattern="git reset --hard*",
        action="deny",
        reason="destructive git reset denied",
    ),
    PermissionRule(
        category="external_directory",
        pattern="*",
        action="ask",
        reason="external paths require approval",
    ),
    PermissionRule(category="task", pattern="*", action="allow", reason="delegation is allowed"),
    PermissionRule(category="skill", pattern="*", action="allow", reason="skills are allowed"),
    PermissionRule(category="mcp", pattern="*", action="ask", reason="MCP requires approval"),
    PermissionRule(category="lsp", pattern="*", action="allow", reason="LSP read-only by default"),
    PermissionRule(
        category="webfetch",
        pattern="*",
        action="allow",
        reason="web fetches are read-only",
    ),
    PermissionRule(
        category="websearch",
        pattern="*",
        action="allow",
        reason="web searches are read-only",
    ),
    PermissionRule(
        category="question",
        pattern="*",
        action="allow",
        reason="asking the user is allowed",
    ),
    PermissionRule(
        category="github",
        pattern="*",
        action="ask",
        reason="GitHub mutations require approval",
    ),
    PermissionRule(
        category="github",
        pattern="list",
        action="allow",
        reason="listing pull requests is read-only",
    ),
    PermissionRule(
        category="github",
        pattern="view",
        action="allow",
        reason="viewing a pull request is read-only",
    ),
]


def _user_config_path() -> Path:
    if configured := os.environ.get("NOAH_CODE_CONFIG"):
        return Path(configured).expanduser().resolve()
    return Path.home() / ".config" / "noah-code" / "config.toml"


def user_default_model() -> str | None:
    """Return the explicitly configured cross-repository model, if any."""

    value = _load_toml(_user_config_path()).get("model")
    return value.strip() if isinstance(value, str) and value.strip() else None


def user_permission_mode() -> PermissionMode | None:
    """Return an explicitly saved permission preference, including existing flag settings."""
    data = _load_toml(_user_config_path())
    if not any(key in data for key in ("auto_approve", "yolo")):
        return None
    for key in ("auto_approve", "yolo"):
        if key in data and not isinstance(data[key], bool):
            raise ConfigError(f"invalid configuration: {key} must be a boolean")
    if data.get("yolo"):
        return "yolo"
    if data.get("auto_approve") is False:
        return "normal"
    return "auto"


def _save_user_setting(
    key: str,
    value: str | bool | list[str],
    *,
    table: str | None = None,
) -> Path:
    """Edit one setting without losing TOML syntax, comments, or other values."""
    return _save_user_settings({key: value}, table=table)


def _save_user_settings(values: dict[str, Any], *, table: str | None = None) -> Path:
    """Atomically save related settings without losing other values or comments."""

    path = _user_config_path()
    existing = path.read_text() if path.is_file() else ""
    try:
        tomllib.loads(existing)
        document = tomlkit.parse(existing)
        target = document if table is None else document.setdefault(table, tomlkit.table())
        if not isinstance(target, MutableMapping):
            raise ConfigError(f"invalid configuration in {path}: {table} must be a table")
        for key, value in values.items():
            target[key] = value
        content = tomlkit.dumps(document)
        tomllib.loads(content)
    except (tomllib.TOMLDecodeError, TOMLKitError) as exc:
        raise ConfigError(f"cannot update configuration in {path}: {exc}") from exc

    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, temporary_name = tempfile.mkstemp(prefix=".config-", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def save_user_permission_mode(mode: str) -> Path:
    """Persist the cross-repository permission default in one atomic write."""
    return _save_user_settings(permission_mode_flags(mode))


def save_user_default_model(model: str) -> Path:
    """Persist the cross-repository default model."""

    selected = model.strip()
    if not selected or any(character.isspace() for character in selected):
        raise ValueError("model must be a non-empty name without whitespace")
    return _save_user_setting("model", selected)


def save_user_reasoning_effort(effort: str) -> Path:
    """Persist the cross-repository reasoning effort."""

    selected = effort.strip().lower()
    if selected not in REASONING_EFFORTS:
        raise ValueError(
            "reasoning effort must be default, none, minimal, low, medium, high, or xhigh"
        )
    return _save_user_setting("reasoning_effort", selected)


def save_user_theme(theme: str) -> Path:
    """Persist the UI theme (including ``"auto"`` and custom JSON themes)."""

    normalized = theme.strip().lower()
    palette = get_theme(normalized)
    persisted = AUTO_THEME_NAME if normalized == AUTO_THEME_NAME else palette.name
    return _save_user_setting("theme", persisted, table="ui")


def save_user_favorite_models(models: list[str]) -> Path:
    """Persist the user's favorite model keys for the 1-step model picker."""

    deduped = list(dict.fromkeys(item.strip() for item in models if item and item.strip()))
    return _save_user_setting("favorite_models", deduped, table="ui")


def save_user_recent_models(models: list[str], *, limit: int = 12) -> Path:
    """Persist the user's most recently selected model keys."""

    deduped = list(dict.fromkeys(item.strip() for item in models if item and item.strip()))[:limit]
    return _save_user_setting("recent_models", deduped, table="ui")


def save_user_animations(enabled: bool) -> Path:
    """Persist the reduced-motion preference."""

    return _save_user_setting("animations", enabled, table="ui")


def _project_config_path(workspace: Path) -> Path:
    return workspace / ".noah-code" / "config.toml"


# Only these settings may come from a repository. New options stay user-only
# until explicitly reviewed; unknown names still reach validation for typo errors.
_PROJECT_CONFIG_KEYS = frozenset(
    {
        "model", "reasoning_effort", "lightweight_model", "max_iterations",
        "cell_timeout", "command_timeout", "summarization", "ui", "sampling",
        "max_file_bytes", "max_output_chars", "undo_blob_limit",
    }
)


def _load_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        with path.open("rb") as fh:
            data = tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        # TOMLDecodeError's message carries the line/column of the failure.
        raise ConfigError(f"invalid TOML in {path}: {exc}") from exc
    return data if isinstance(data, dict) else {}


def _load_project_toml(path: Path) -> dict[str, Any]:
    data = _load_toml(path)
    filtered: dict[str, Any] = {}
    for key, value in data.items():
        if (
            key in _PROJECT_CONFIG_KEYS
            or key not in NoahCodeConfig.model_fields
            or (key == "mode" and value == "plan")
        ):
            if key == "ui" and isinstance(value, dict) and "keybinds" in value:
                value = {k: v for k, v in value.items() if k != "keybinds"}
            filtered[key] = value
    return filtered


def effective_keybind_overrides(config: NoahCodeConfig) -> dict[str, str | None]:
    """Return user leader keybind overrides merged from ``[ui.keybinds]`` and ``[keybinds]``."""

    merged: dict[str, str | None] = {}
    ui_kb = getattr(getattr(config, "ui", None), "keybinds", None)
    if isinstance(ui_kb, dict):
        merged.update(ui_kb)
    root_kb = getattr(config, "keybinds", None)
    if isinstance(root_kb, dict):
        merged.update(root_kb)
    return merged


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _env_overrides() -> dict[str, Any]:
    out: dict[str, Any] = {}
    if model := os.environ.get("NOAH_CODE_MODEL"):
        out["model"] = model
    if light := os.environ.get("NOAH_CODE_LIGHTWEIGHT_MODEL"):
        out["lightweight_model"] = light
    if reasoning_effort := os.environ.get("NOAH_CODE_REASONING_EFFORT"):
        out["reasoning_effort"] = reasoning_effort.lower()
    if auto := os.environ.get("NOAH_CODE_AUTO"):
        selected = "auto" if auto.lower() in {"1", "true", "yes", "on"} else "normal"
        out.update(permission_mode_flags(selected))
    if session_dir := os.environ.get("NOAH_CODE_SESSION_DIR"):
        out["session_dir"] = session_dir
    if mode := os.environ.get("NOAH_CODE_MODE"):
        out["mode"] = mode.lower()
    if unsafe := os.environ.get("NOAH_CODE_UNSAFE_INPROCESS"):
        out["unsafe_inprocess_code_execution"] = unsafe.lower() in {"1", "true", "yes", "on"}
    if auto_update := os.environ.get("NOAH_CODE_AUTO_UPDATE"):
        out["updates"] = {"auto_install": auto_update.lower() in {"1", "true", "yes", "on"}}
    if efficiency_profile := os.environ.get("NOAH_CODE_EFFICIENCY"):
        out["efficiency"] = {"profile": efficiency_profile.lower()}
    if max_iterations := os.environ.get("NOAH_CODE_MAX_ITERATIONS"):
        try:
            out["max_iterations"] = int(max_iterations)
        except ValueError:
            raise ConfigError(
                "NOAH_CODE_MAX_ITERATIONS must be an integer >= 1"
            ) from None
    raw_idle_timeout = os.environ.get("NOAH_DAEMON_IDLE_TIMEOUT")
    if raw_idle_timeout is None or raw_idle_timeout == "":
        raw_idle_timeout = os.environ.get("NOAH_CODE_DAEMON_IDLE_TIMEOUT")
    if raw_idle_timeout is not None and raw_idle_timeout != "":
        try:
            idle_timeout = float(raw_idle_timeout)
        except ValueError:
            raise ConfigError(
                "NOAH_DAEMON_IDLE_TIMEOUT must be a finite number >= 0"
            ) from None
        if not math.isfinite(idle_timeout) or idle_timeout < 0:
            raise ConfigError("NOAH_DAEMON_IDLE_TIMEOUT must be a finite number >= 0")
        out.setdefault("daemon", {})["idle_timeout_seconds"] = idle_timeout
    return out


def _summarize_validation_error(exc: ValidationError, *, limit: int = 3) -> str:
    """Compress a pydantic ValidationError into a single-line summary."""

    errors = exc.errors()
    parts = []
    for error in errors[:limit]:
        location = ".".join(str(part) for part in error["loc"]) or "(root)"
        parts.append(f"{location}: {error['msg']}")
    if len(errors) > limit:
        parts.append(f"(+{len(errors) - limit} more)")
    return "; ".join(parts)


def load_config(
    workspace: Path,
    *,
    cli_overrides: dict[str, Any] | None = None,
) -> NoahCodeConfig:
    """Load config with precedence: defaults < user < project < env < CLI."""
    merged: dict[str, Any] = {
        "permission_rules": [r.model_dump() for r in DEFAULT_PERMISSION_RULES],
    }
    merged = _deep_merge(merged, _load_toml(_user_config_path()))
    merged = _deep_merge(merged, _load_project_toml(_project_config_path(workspace)))
    merged = _deep_merge(merged, _env_overrides())
    if cli_overrides:
        cleaned = {k: v for k, v in cli_overrides.items() if v is not None}
        extra_rules = cleaned.pop("extra_permission_rules", None)
        merged = _deep_merge(merged, cleaned)
        if extra_rules:
            # CLI --allow/--deny rules append after file rules; the engine is
            # last-match-wins, so explicit denies outrank earlier allows.
            existing = list(merged.get("permission_rules") or [])
            merged["permission_rules"] = [*existing, *extra_rules]
    try:
        return NoahCodeConfig.model_validate(merged)
    except ValidationError as exc:
        files = [
            str(path)
            for path in (_user_config_path(), _project_config_path(workspace))
            if path.is_file()
        ]
        where = f" in {', '.join(files)}" if files else ""
        detail = _summarize_validation_error(exc)
        raise ConfigError(f"invalid configuration{where}: {detail}") from exc


def config_sources(workspace: Path) -> dict[str, Path | None]:
    """Return config file locations for diagnostics."""
    user = _user_config_path()
    project = _project_config_path(workspace)
    return {
        "user": user if user.is_file() else None,
        "project": project if project.is_file() else None,
    }
