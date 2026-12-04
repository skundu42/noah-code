"""Tests for fast parallel self-healing ``noah doctor`` diagnostics."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from noah_code import __version__, doctor
from noah_code.doctor import DoctorCheck, DoctorReport, format_doctor_report, run_doctor


def _clear_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "NOAH_CODE_MODEL",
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
        "GH_TOKEN",
        "GITHUB_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)


def test_run_doctor_default_is_fast_and_never_imports_litellm(tmp_path: Path) -> None:
    script = f"""
import json, sys, time
from pathlib import Path
from noah_code.doctor import run_doctor

t0 = time.perf_counter()
report = run_doctor(Path({str(tmp_path)!r}))
elapsed_ms = (time.perf_counter() - t0) * 1000
print(json.dumps({{
    "elapsed_ms": elapsed_ms,
    "names": [c.name for c in report.checks],
    "loaded": [m for m in ("litellm", "nooa", "textual", "httpx") if m in sys.modules],
}}))
"""
    env = {**os.environ, "GH_TOKEN": "stub-for-fast-local-check"}
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["loaded"] == [], f"doctor eagerly imported heavy modules: {payload['loaded']}"
    assert payload["elapsed_ms"] < 500.0, f"doctor took too long: {payload['elapsed_ms']:.1f}ms"
    for expected in (
        "python",
        "install",
        "workspace",
        "git",
        "ripgrep",
        "sandbox",
        "auth",
        "config",
        "provider",
        "textual",
        "github",
        "daemon",
        "lsp",
    ):
        assert expected in payload["names"]
    assert "llm" not in payload["names"]


def test_doctor_strict_mode_and_alternate_ready_providers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_provider_env(monkeypatch)
    monkeypatch.setenv("NOAH_CODE_MODEL", "openai/gpt-5.3-codex")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-do-not-leak")
    monkeypatch.setenv("GH_TOKEN", "gh-token")

    report = run_doctor(tmp_path, strict=False)
    provider = report.check_by_name("provider")
    assert provider is not None
    assert provider.status == "warn"
    assert "OPENAI_API_KEY" in provider.summary
    assert provider.detail is not None
    assert "anthropic (ANTHROPIC_API_KEY)" in provider.detail
    assert provider.fix is not None
    assert "noah --model anthropic/" in provider.fix
    assert "sk-ant-do-not-leak" not in format_doctor_report(report)
    assert "sk-ant-do-not-leak" not in format_doctor_report(report, as_json=True)
    assert report.ok is True
    assert report.exit_code == 0

    strict_report = run_doctor(tmp_path, strict=True)
    strict_provider = strict_report.check_by_name("provider")
    assert strict_provider is not None
    assert strict_provider.status == "fail"
    assert strict_report.ok is False
    assert strict_report.exit_code == 1


def test_doctor_auth_json_permissions_and_malformed_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_provider_env(monkeypatch)
    monkeypatch.setenv("GH_TOKEN", "gh-token")
    auth_path = Path(os.environ["XDG_DATA_HOME"]) / "noah-code" / "auth.json"
    auth_path.parent.mkdir(parents=True, exist_ok=True)
    auth_path.write_text(json.dumps({"openai": {"type": "api", "key": "secret-key"}}))
    auth_path.chmod(0o644)

    report = run_doctor(tmp_path)
    auth = report.check_by_name("auth")
    assert auth is not None
    assert auth.status == "warn"
    assert "0644" in auth.summary
    assert auth.fix == f"chmod 600 {auth_path}"
    # Doctor is read-only and must not silently hide permission warnings.
    assert stat.S_IMODE(auth_path.stat().st_mode) == 0o644
    assert "secret-key" not in format_doctor_report(report, as_json=True)

    auth_path.chmod(0o600)
    ok_report = run_doctor(tmp_path)
    ok_auth = ok_report.check_by_name("auth")
    assert ok_auth is not None
    assert ok_auth.status == "ok"
    assert "mode 0600" in ok_auth.summary
    assert "1 stored provider" in ok_auth.summary

    auth_path.write_text("{not-json")
    bad_report = run_doctor(tmp_path)
    bad_auth = bad_report.check_by_name("auth")
    assert bad_auth is not None
    assert bad_auth.status == "fail"
    assert bad_report.exit_code == 1

    auth_path.unlink()
    auth_path.mkdir()
    dir_report = run_doctor(tmp_path)
    dir_auth = dir_report.check_by_name("auth")
    assert dir_auth is not None
    assert dir_auth.status == "fail"


def test_doctor_sandbox_checks_macos_and_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor.sys, "platform", "darwin")
    monkeypatch.setattr(doctor.ctypes.util, "find_library", lambda _name: "/usr/lib/libsandbox.dylib")
    assert doctor._check_sandbox().status == "ok"

    monkeypatch.setattr(doctor.ctypes.util, "find_library", lambda _name: None)
    assert doctor._check_sandbox().status == "fail"

    monkeypatch.setattr(doctor.sys, "platform", "linux")
    monkeypatch.setattr(doctor.platform, "release", lambda: "6.8.0-generic")
    monkeypatch.setattr(doctor, "_read_linux_lsm", lambda: "lockdown,capability,landlock,yama")
    assert doctor._check_sandbox().status == "ok"

    monkeypatch.setattr(doctor, "_read_linux_lsm", lambda: "capability,yama")
    assert doctor._check_sandbox().status == "fail"

    monkeypatch.setattr(doctor, "_read_linux_lsm", lambda: None)
    assert doctor._check_sandbox().status == "warn"

    monkeypatch.setattr(doctor.platform, "release", lambda: "5.4.0-legacy")
    assert doctor._check_sandbox().status == "fail"


def test_doctor_workspace_config_python_textual_rg_and_git_checks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_provider_env(monkeypatch)
    monkeypatch.setenv("GH_TOKEN", "gh-token")

    # Missing workspace produces hard failure.
    missing = run_doctor(tmp_path / "does-not-exist")
    ws_check = missing.check_by_name("workspace")
    assert ws_check is not None and ws_check.status == "fail"
    assert missing.exit_code == 1

    # Missing ripgrep produces warn + install hint; non-git dir produces git warn.
    real_which = doctor.shutil.which
    monkeypatch.setattr(
        doctor.shutil, "which", lambda name: None if name == "rg" else real_which(name)
    )
    report = run_doctor(tmp_path)
    rg = report.check_by_name("ripgrep")
    assert rg is not None and rg.status == "warn" and rg.fix
    git = report.check_by_name("git")
    assert git is not None and git.status == "warn" and "not a git repository" in git.summary

    # Broken config produces hard failure.
    cfg_path = Path(os.environ["NOAH_CODE_CONFIG"])
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text("not valid toml = = =\n")
    bad_cfg = run_doctor(tmp_path)
    cfg_check = bad_cfg.check_by_name("config")
    assert cfg_check is not None and cfg_check.status == "fail"
    assert bad_cfg.exit_code == 1
    cfg_path.unlink()

    # Missing textual fails cleanly.
    monkeypatch.setattr(doctor.importlib.util, "find_spec", lambda _name: None)
    assert doctor._check_textual().status == "fail"

    # Unsupported Python fails cleanly.
    monkeypatch.setattr(doctor.sys, "version_info", (3, 14, 0, "final", 0))
    py_check = doctor._check_python()
    assert py_check.status == "fail"
    assert "3.14.0" in py_check.summary


def test_doctor_github_missing_and_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_provider_env(monkeypatch)
    monkeypatch.setattr(doctor.shutil, "which", lambda _name: None)
    missing = doctor._check_github(tmp_path, deep=False)
    assert missing.status == "warn"
    assert missing.fix and "gh auth login" in missing.fix

    monkeypatch.setattr(doctor.shutil, "which", lambda _name: "/usr/bin/gh")

    def slow_gh(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(cmd="gh", timeout=1.0)

    monkeypatch.setattr(doctor.subprocess, "run", slow_gh)
    timed_out = doctor._check_github(tmp_path, deep=False)
    assert timed_out.status == "warn"
    assert "timed out" in timed_out.summary


def test_doctor_daemon_status_fn_and_lazy_daemon_client(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_provider_env(monkeypatch)
    monkeypatch.setenv("GH_TOKEN", "gh-token")

    running = run_doctor(
        tmp_path,
        daemon_status_fn=lambda: {
            "running": True,
            "pid": 4321,
            "version": __version__,
            "socket_path": "/tmp/noah.sock",
        },
    )
    d_ok = running.check_by_name("daemon")
    assert d_ok is not None and d_ok.status == "ok" and "pid=4321" in d_ok.summary

    mismatch = run_doctor(
        tmp_path,
        daemon_status_fn=lambda: SimpleNamespace(
            running=True, pid=99, version="0.0.1", socket_path="/tmp/old.sock"
        ),
    )
    d_warn = mismatch.check_by_name("daemon")
    assert d_warn is not None and d_warn.status == "warn"
    assert d_warn.fix and "noah daemon restart" in d_warn.fix

    broken = run_doctor(
        tmp_path,
        daemon_status_fn=lambda: (_ for _ in ()).throw(RuntimeError("socket refused")),
    )
    d_err = broken.check_by_name("daemon")
    assert d_err is not None and d_err.status == "warn"

    # Lazy import of noah_code.daemon_client when daemon_status_fn is omitted.
    fake_client = SimpleNamespace(
        daemon_status=lambda: {"running": True, "pid": 777, "version": __version__}
    )
    monkeypatch.setitem(sys.modules, "noah_code.daemon_client", fake_client)
    auto = run_doctor(tmp_path)
    d_auto = auto.check_by_name("daemon")
    assert d_auto is not None and d_auto.status == "ok" and "pid=777" in d_auto.summary


def test_doctor_deep_mode_validates_get_llm_client(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_provider_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-ok")
    monkeypatch.setenv("NOAH_CODE_MODEL", "openai/gpt-5.3-codex")
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None if name == "gh" else "/usr/bin/git")

    import noah_code.llm as llm_mod

    monkeypatch.setattr(
        llm_mod,
        "get_llm_client",
        lambda model: SimpleNamespace(model=model),
    )
    ok_report = run_doctor(tmp_path, deep=True)
    llm_check = ok_report.check_by_name("llm")
    assert llm_check is not None and llm_check.status == "ok"
    assert "openai/gpt-5.3-codex" in llm_check.summary

    monkeypatch.setattr(
        llm_mod,
        "get_llm_client",
        lambda _model: (_ for _ in ()).throw(ValueError("bad alias")),
    )
    bad_report = run_doctor(tmp_path, deep=True)
    bad_llm = bad_report.check_by_name("llm")
    assert bad_llm is not None and bad_llm.status == "fail"
    assert bad_report.exit_code == 1


def test_format_doctor_report_text_and_json(tmp_path: Path) -> None:
    report = DoctorReport(
        workspace=tmp_path,
        version="3.0.0",
        checks=(
            DoctorCheck("python", "ok", "Python 3.13.12"),
            DoctorCheck("ripgrep", "warn", "rg missing", fix="brew install ripgrep"),
            DoctorCheck("config", "fail", "invalid TOML", detail="line 1", fix="fix config.toml"),
        ),
        duration_ms=42.3,
        deep=False,
        strict=True,
    )
    text = format_doctor_report(report)
    assert "[ ok ] python" in text
    assert "[warn] ripgrep" in text
    assert "fix: brew install ripgrep" in text
    assert "[FAIL] config" in text
    assert "doctor: FAIL (1 ok, 1 warn, 1 fail)" in text

    parsed = json.loads(format_doctor_report(report, as_json=True))
    assert parsed["ok"] is False
    assert parsed["exit_code"] == 1
    assert parsed["counts"] == {"ok": 1, "warn": 1, "fail": 1}
    assert [c["name"] for c in parsed["checks"]] == ["python", "ripgrep", "config"]


def test_run_doctor_executes_slow_checks_in_parallel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify slow checks overlap concurrently in the thread pool."""

    def slow_check(name: str):
        def _run(*_args, **_kwargs) -> DoctorCheck:
            time.sleep(0.08)
            return DoctorCheck(name=name, status="ok", summary="ok")

        return _run

    monkeypatch.setattr(doctor, "_check_install", slow_check("install"))
    monkeypatch.setattr(doctor, "_check_git", slow_check("git"))
    monkeypatch.setattr(doctor, "_check_github", slow_check("github"))
    monkeypatch.setattr(doctor, "_check_daemon", slow_check("daemon"))

    t0 = time.perf_counter()
    report = run_doctor(tmp_path)
    elapsed = time.perf_counter() - t0
    assert report.ok is True
    # 4 checks x 80ms = 320ms serial; in parallel should finish well under 220ms.
    assert elapsed < 0.25


def test_doctor_lsp_check_reports_ready_missing_disabled_and_is_fast(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_provider_env(monkeypatch)
    monkeypatch.setenv("GH_TOKEN", "gh-token")
    fake_home = tmp_path / "home"
    fake_path = tmp_path / "empty_bin"
    fake_path.mkdir()
    ws = tmp_path / "repo"
    ws.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("PATH", str(fake_path))
    monkeypatch.delenv("GOPATH", raising=False)

    # 1. Empty workspace -> ok
    empty_check = doctor._check_lsp(ws, None)
    assert empty_check.status == "ok"
    assert "no supported" in empty_check.summary

    # 2. Disabled in configuration -> ok
    disabled_cfg = SimpleNamespace(lsp=SimpleNamespace(enabled=False))
    disabled_check = doctor._check_lsp(ws, disabled_cfg)
    assert disabled_check.status == "ok"
    assert "disabled" in disabled_check.summary

    # 3. Project-local binary ready -> ok
    web = ws / "apps" / "web"
    web.mkdir(parents=True)
    (web / "tsconfig.json").write_text("{}\n")
    (web / "index.ts").write_text("export const ok = true;\n")
    vtsls = web / "node_modules" / ".bin" / "vtsls"
    vtsls.parent.mkdir(parents=True)
    vtsls.write_text("#!/bin/sh\nexit 0\n")
    vtsls.chmod(0o755)

    # Ensure zero subprocesses are invoked by _check_lsp.
    def _forbid_subprocess(*_args, **_kwargs):
        raise AssertionError("_check_lsp must never spawn subprocesses")

    monkeypatch.setattr(subprocess, "run", _forbid_subprocess)

    ready_check = doctor._check_lsp(ws, None)
    assert ready_check.status == "ok"
    assert "vtsls via project" in ready_check.summary

    # 4. Mixed ready + missing -> warn (never fail) with install hint
    (ws / "main.zig").write_text("pub fn main() void {}\n")
    mixed_check = doctor._check_lsp(ws, None)
    assert mixed_check.status == "warn"
    assert "zig" in mixed_check.summary
    assert mixed_check.detail is not None and "vtsls via project" in mixed_check.detail
    assert mixed_check.fix is not None and "zls" in mixed_check.fix
    assert mixed_check.duration_ms < 50.0
