"""Regression tests guarding CLI and module cold-start import latency."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import pytest

from noah_code import __version__

_HEAVY_EXTERNAL_MODULES = (
    "textual",
    "litellm",
    "pygments",
    "httpx",
    "opentelemetry",
    "mcp",
    "nooa",
)

_CLI_FORBIDDEN_MODULES = (
    *_HEAVY_EXTERNAL_MODULES,
    "pydantic",
    "tomlkit",
    "yaml",
    "rich",
    "asyncio",
    "noah_code.host",
    "noah_code.agent",
    "noah_code.llm",
    "noah_code.model_streaming",
    "noah_code.ui.textual_app",
    "noah_code.ui.console",
    "noah_code.mcp_setup",
    "noah_code.telemetry",
    "noah_code.providers",
    "noah_code.provider_discovery",
    "noah_code.service",
    "noah_code.acp",
    "noah_code.config",
    "noah_code.sessions",
    "noah_code.updates",
    "noah_code.doctor",
    "noah_code.daemon",
    "noah_code.daemon_paths",
    "noah_code.daemon_client",
    "noah_code.remote_host",
)


def _run_python(code: str, *, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_importing_cli_skips_heavy_modules() -> None:
    script = (
        "import json, sys, noah_code.cli; "
        f"forbidden = {_CLI_FORBIDDEN_MODULES!r}; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "print(json.dumps(loaded))"
    )
    proc = _run_python(script)
    assert proc.returncode == 0, proc.stderr
    loaded = json.loads(proc.stdout)
    assert loaded == [], f"noah_code.cli eagerly imported heavy modules: {loaded}"


@pytest.mark.parametrize(
    ("module_name", "extra_forbidden"),
    [
        ("noah_code.llm", ("pydantic", "tomlkit", "asyncio")),
        ("noah_code.model_catalog", ("pydantic", "importlib.metadata")),
        ("noah_code.model_streaming", ("pydantic", "asyncio")),
        ("noah_code.providers", ("yaml", "pydantic")),
        ("noah_code.provider_discovery", ("yaml", "rich", "click", "asyncio")),
        ("noah_code.telemetry", ("pydantic", "noah_code.redaction")),
        ("noah_code.mcp_setup", ("pydantic", "tomlkit", "asyncio")),
        ("noah_code.ui", ("noah_code.ui.textual_app", "noah_code.ui.console")),
    ],
)
def test_importing_lazy_module_skips_heavy_sdks(
    module_name: str, extra_forbidden: tuple[str, ...]
) -> None:
    forbidden = (*_HEAVY_EXTERNAL_MODULES, *extra_forbidden)
    script = (
        f"import json, sys, {module_name}; "
        f"forbidden = {forbidden!r}; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "print(json.dumps(loaded))"
    )
    proc = _run_python(script)
    assert proc.returncode == 0, proc.stderr
    loaded = json.loads(proc.stdout)
    assert loaded == [], f"{module_name} eagerly imported heavy modules: {loaded}"


@pytest.mark.parametrize("flag", ["--version", "--help"])
def test_cli_version_and_help_run_cleanly_without_heavy_imports(flag: str) -> None:
    script = (
        "import io, json, sys, contextlib, noah_code.cli; "
        "buf = io.StringIO(); "
        "code = 0\n"
        "with contextlib.redirect_stdout(buf):\n"
        "    try:\n"
        f"        noah_code.cli.main([{flag!r}])\n"
        "    except SystemExit as exc:\n"
        "        code = exc.code or 0\n"
        f"forbidden = {_CLI_FORBIDDEN_MODULES!r}\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "print(json.dumps({'code': code, 'out': buf.getvalue(), 'loaded': loaded}))\n"
    )
    t0 = time.perf_counter()
    proc = _run_python(script)
    elapsed = time.perf_counter() - t0
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["code"] == 0
    assert payload["loaded"] == [], f"`noah {flag}` eagerly loaded: {payload['loaded']}"
    if flag == "--version":
        assert __version__ in payload["out"]
    else:
        assert "Subcommands:" in payload["out"]
    assert elapsed < 2.0, f"`noah {flag}` took unexpectedly long: {elapsed:.2f}s"


def test_module_entrypoint_version_is_fast() -> None:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "noah_code", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    assert proc.returncode == 0, proc.stderr
    assert __version__ in proc.stdout
    assert elapsed < 2.0, f"`python -m noah_code --version` took {elapsed:.2f}s"


def test_noop_runtime_helpers_do_not_pull_heavy_sdks() -> None:
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("OTEL_", "OPENAI_", "OPENROUTER_", "ANTHROPIC_", "GEMINI_", "GOOGLE_"))
    }
    script = """
import asyncio, json, sys
from noah_code.llm import reasoning_overrides
from noah_code.model_streaming import model_stream, stream_chunk_counter, with_model_streaming
from noah_code.mcp_setup import get_mcp_server_health, is_mcp_tool_error
from noah_code.provider_discovery import discover_models
from noah_code.telemetry import setup_agent_telemetry
from noah_code.config import TracingConfig

assert reasoning_overrides("high") == {"reasoning_effort": "high"}
sentinel = object()
assert with_model_streaming(sentinel) is sentinel
with model_stream(None), stream_chunk_counter() as counter:
    assert counter.chunks == 0

assert is_mcp_tool_error(RuntimeError("not mcp")) is False
assert get_mcp_server_health() == {}

t_off = setup_agent_telemetry(TracingConfig(enabled=False), session_id="s1", model="m", jsonl_dir=None)
assert t_off.enabled is False
t_nodest = setup_agent_telemetry(
    TracingConfig(enabled=True, jsonl_enabled=False), session_id="s2", model="m", jsonl_dir=None
)
assert t_nodest.enabled is False

res = asyncio.run(discover_models("openai"))
assert res.source == "catalog"

forbidden = ("textual", "litellm", "pygments", "httpx", "opentelemetry", "mcp", "nooa")
loaded = [m for m in forbidden if m in sys.modules]
print(json.dumps(loaded))
"""
    proc = _run_python(script, env=clean_env)
    assert proc.returncode == 0, proc.stderr
    loaded = json.loads(proc.stdout)
    assert loaded == [], f"No-op runtime helpers eagerly imported: {loaded}"


def test_lazy_llm_and_streaming_classes_preserve_inheritance_and_identity() -> None:
    import litellm
    from nooa.unifiedllm.unifiedllm import UnifiedLLM

    import noah_code.llm as llm_mod
    import noah_code.model_streaming as streaming_mod

    resilient_a = llm_mod.ResilientLLM
    resilient_b = llm_mod.ResilientLLM
    assert resilient_a is resilient_b
    assert issubclass(resilient_a, UnifiedLLM)
    assert not getattr(resilient_a, "__abstractmethods__", frozenset())
    assert resilient_a.__module__ == "noah_code.llm"
    assert resilient_a.__qualname__ == "ResilientLLM"

    streaming_a = streaming_mod.StreamingLLM
    streaming_b = streaming_mod.StreamingLLM
    assert streaming_a is streaming_b
    assert issubclass(streaming_a, UnifiedLLM)
    assert not getattr(streaming_a, "__abstractmethods__", frozenset())
    assert streaming_a.__module__ == "noah_code.model_streaming"
    assert streaming_a.__qualname__ == "StreamingLLM"

    obs_a = streaming_mod._ObservedStream
    obs_b = streaming_mod._ObservedStream
    assert obs_a is obs_b
    assert issubclass(obs_a, litellm.CustomStreamWrapper)
    assert obs_a.__module__ == "noah_code.model_streaming"
    assert obs_a.__qualname__ == "_ObservedStream"


def test_daemon_client_is_strictly_stdlib_only() -> None:
    forbidden = (
        *_HEAVY_EXTERNAL_MODULES,
        "pydantic",
        "tomlkit",
        "yaml",
        "rich",
        "click",
        "asyncio",
        "noah_code.host",
        "noah_code.agent",
        "noah_code.service",
        "noah_code.config",
        "noah_code.sessions",
        "noah_code.providers",
        "noah_code.updates",
        "noah_code.doctor",
        "noah_code.daemon",
        "noah_code.remote_host",
    )
    required_exports = (
        "DaemonClient",
        "DaemonConnection",
        "DaemonError",
        "ensure_daemon_running",
        "daemon_status",
        "stop_daemon",
        "restart_daemon",
        "restart_daemon_if_idle",
        "read_daemon_logs",
        "run_via_daemon",
    )
    script = (
        "import json, sys, noah_code.daemon_client as dc; "
        f"forbidden = {forbidden!r}; "
        f"exports = {required_exports!r}; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "missing = [e for e in exports if not hasattr(dc, e)]; "
        "print(json.dumps({'loaded': loaded, 'missing': missing}))"
    )
    proc = _run_python(script)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["missing"] == [], f"daemon_client missing exports: {payload['missing']}"
    assert payload["loaded"] == [], f"daemon_client eagerly imported non-stdlib: {payload['loaded']}"


def test_daemon_status_and_doctor_cli_skip_heavy_sdks(tmp_path) -> None:
    daemon_dir = tmp_path / "daemon-run"
    daemon_dir.mkdir(mode=0o700)
    env = {
        **os.environ,
        "NOAH_DAEMON_DIR": str(daemon_dir),
        "NOAH_CODE_CONFIG": str(tmp_path / "missing-config.toml"),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "GH_TOKEN": "stub-token-for-fast-doctor",
    }

    # `noah daemon status --json` must not load pydantic/rich/textual/nooa/litellm/asyncio.
    status_forbidden = (
        *_HEAVY_EXTERNAL_MODULES,
        "pydantic",
        "tomlkit",
        "yaml",
        "rich",
        "asyncio",
        "noah_code.host",
        "noah_code.service",
        "noah_code.config",
        "noah_code.sessions",
        "noah_code.remote_host",
    )
    status_script = (
        "import io, json, sys, contextlib, noah_code.cli; "
        "buf = io.StringIO(); code = 0\n"
        "with contextlib.redirect_stdout(buf):\n"
        "    try:\n"
        "        noah_code.cli.main(['daemon', 'status', '--json'])\n"
        "    except SystemExit as exc:\n"
        "        code = exc.code or 0\n"
        f"forbidden = {status_forbidden!r}\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "print(json.dumps({'code': code, 'out': buf.getvalue(), 'loaded': loaded}))\n"
    )
    proc = _run_python(status_script, env=env)
    assert proc.returncode == 0, proc.stderr
    res = json.loads(proc.stdout)
    assert res["code"] == 0
    assert res["loaded"] == [], f"`noah daemon status` loaded heavy modules: {res['loaded']}"
    parsed_status = json.loads(res["out"])
    assert parsed_status["running"] is False

    # `noah doctor --json` must not load heavy LLM/TUI SDKs.
    doctor_forbidden = (*_HEAVY_EXTERNAL_MODULES, "rich")
    doctor_script = (
        "import io, json, sys, contextlib, noah_code.cli; "
        "buf = io.StringIO(); code = 0\n"
        "with contextlib.redirect_stdout(buf):\n"
        "    try:\n"
        f"        noah_code.cli.main(['doctor', '--json', {str(tmp_path)!r}])\n"
        "    except SystemExit as exc:\n"
        "        code = exc.code or 0\n"
        f"forbidden = {doctor_forbidden!r}\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "print(json.dumps({'code': code, 'out': buf.getvalue(), 'loaded': loaded}))\n"
    )
    doc_proc = _run_python(doctor_script, env=env)
    assert doc_proc.returncode == 0, doc_proc.stderr
    doc_res = json.loads(doc_proc.stdout)
    assert doc_res["loaded"] == [], f"`noah doctor` loaded heavy modules: {doc_res['loaded']}"
    doc_payload = json.loads(doc_res["out"])
    assert any(c["name"] == "daemon" for c in doc_payload["checks"])
