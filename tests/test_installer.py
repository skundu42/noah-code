"""POSIX bootstrap installer tests."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
INSTALL_SH = REPO_ROOT / "install.sh"


def _make_shim_dir(
    tmp_path: Path,
    *,
    os_name: str = "Darwin",
    arch_name: str = "arm64",
    include_rg: bool = False,
) -> Path:
    shim_dir = tmp_path / "shim"
    shim_dir.mkdir(parents=True, exist_ok=True)
    for cmd in ("cat", "mktemp", "rm"):
        resolved = shutil.which(cmd)
        assert resolved is not None, f"expected {cmd} on host PATH"
        link = shim_dir / cmd
        if not link.exists():
            link.symlink_to(resolved)

    uname = shim_dir / "uname"
    uname.write_text(
        "#!/bin/sh\n"
        'case "${1:-}" in\n'
        f"    -s) printf '%s\\n' '{os_name}' ;;\n"
        f"    -m) printf '%s\\n' '{arch_name}' ;;\n"
        f"    *) printf '%s\\n' '{os_name}' ;;\n"
        "esac\n"
    )
    uname.chmod(0o700)

    if include_rg:
        rg = shim_dir / "rg"
        rg.write_text("#!/bin/sh\nprintf 'ripgrep 14.0.0\\n'\n")
        rg.chmod(0o700)

    return shim_dir


def _make_fake_noah(
    bin_dir: Path,
    *,
    noah_log: Path,
    version_fail: bool = False,
) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    noah = bin_dir / "noah"
    version_body = (
        "printf 'boom\\n' >&2\n        exit 1"
        if version_fail
        else "printf 'noah-code 3.0.0\\n'\n        exit 0"
    )
    noah.write_text(
        "#!/bin/sh\n"
        f'printf \'%s\\n\' "$*" >> "{noah_log}"\n'
        'case "${1:-}" in\n'
        "    --version)\n"
        f"        {version_body}\n"
        "        ;;\n"
        "    *)\n"
        "        exit 0\n"
        "        ;;\n"
        "esac\n"
    )
    noah.chmod(0o700)
    return noah


def _make_fake_uv(
    target_dir: Path,
    *,
    bin_dir: Path,
    uv_log: Path,
    install_fail: bool = False,
) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    uv = target_dir / "uv"
    install_exit = "1" if install_fail else "0"
    uv.write_text(
        "#!/bin/sh\n"
        f'printf \'%s\\n\' "$*" >> "{uv_log}"\n'
        'if [ "${1:-}" = "tool" ] && [ "${2:-}" = "dir" ] && [ "${3:-}" = "--bin" ]; then\n'
        f"    printf '%s\\n' '{bin_dir}'\n"
        "    exit 0\n"
        "fi\n"
        'if [ "${1:-}" = "tool" ] && [ "${2:-}" = "install" ]; then\n'
        f"    exit {install_exit}\n"
        "fi\n"
        "exit 0\n"
    )
    uv.chmod(0o700)
    return uv


def _run_installer(
    tmp_path: Path,
    *,
    args: list[str] | None = None,
    path_entries: list[Path],
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    home_dir = tmp_path / "home"
    home_dir.mkdir(parents=True, exist_ok=True)
    env: dict[str, str] = {
        "HOME": str(home_dir),
        "PATH": ":".join(str(p) for p in path_entries),
    }
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        ["/bin/sh", str(INSTALL_SH), *(args or [])],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )


def test_installer_posix_syntax_check() -> None:
    result = subprocess.run(
        ["/bin/sh", "-n", str(INSTALL_SH)],
        check=False,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("flag", ["--help", "-h"])
def test_installer_help_flag(tmp_path: Path, flag: str) -> None:
    shim = _make_shim_dir(tmp_path)
    result = _run_installer(tmp_path, args=[flag], path_entries=[shim])
    assert result.returncode == 0, result.stderr
    assert "Usage:" in result.stdout
    assert "--uninstall" in result.stdout
    assert "--version" in result.stdout
    assert "NOAH_CODE_PYTHON" in result.stdout
    assert "NOAH_CODE_EXTRAS" in result.stdout
    assert "NOAH_CODE_UV" in result.stdout
    assert "NOAH_CODE_VERSION" in result.stdout


@pytest.mark.parametrize("flag", ["--version", "-V"])
def test_installer_version_flag_prints_version_without_invoking_uv(
    tmp_path: Path, flag: str
) -> None:
    shim = _make_shim_dir(tmp_path)
    uv_dir = tmp_path / "uv-bin"
    uv_log = tmp_path / "uv.log"
    _make_fake_uv(uv_dir, bin_dir=tmp_path / "tool-bin", uv_log=uv_log)

    result = _run_installer(tmp_path, args=[flag], path_entries=[uv_dir, shim])
    assert result.returncode == 0, result.stderr
    assert "noah-code installer" in result.stdout
    assert not uv_log.exists()


@pytest.mark.parametrize(
    "args",
    [["--version", "3.0.0"], ["--version=3.0.0"]],
)
def test_installer_version_flag_pins_package_version(tmp_path: Path, args: list[str]) -> None:
    shim = _make_shim_dir(tmp_path, os_name="Darwin", arch_name="arm64", include_rg=True)
    tool_bin = tmp_path / "tool-bin"
    uv_log = tmp_path / "uv.log"
    noah_log = tmp_path / "noah.log"
    _make_fake_uv(tool_bin, bin_dir=tool_bin, uv_log=uv_log)
    _make_fake_noah(tool_bin, noah_log=noah_log)

    result = _run_installer(tmp_path, args=args, path_entries=[tool_bin, shim])
    assert result.returncode == 0, result.stderr
    assert (
        "tool install --python-preference managed --python 3.12 --upgrade --no-build "
        "noah-code[mcp,tracing]==3.0.0" in uv_log.read_text()
    )


def test_installer_rejects_unknown_flag(tmp_path: Path) -> None:
    shim = _make_shim_dir(tmp_path)
    result = _run_installer(tmp_path, args=["--does-not-exist"], path_entries=[shim])
    assert result.returncode != 0
    assert "unknown option" in result.stderr


def test_installer_uses_managed_python_all_features_and_daemon_restart(
    tmp_path: Path,
) -> None:
    shim = _make_shim_dir(tmp_path, os_name="Linux", arch_name="x86_64", include_rg=True)
    uv_dir = tmp_path / "uv-bin"
    tool_bin = tmp_path / "tool-bin"
    uv_log = tmp_path / "uv.log"
    noah_log = tmp_path / "noah.log"
    _make_fake_uv(uv_dir, bin_dir=tool_bin, uv_log=uv_log)
    _make_fake_noah(tool_bin, noah_log=noah_log)

    result = _run_installer(tmp_path, path_entries=[uv_dir, tool_bin, shim])
    assert result.returncode == 0, result.stderr

    uv_commands = uv_log.read_text()
    assert (
        "tool install --python-preference managed --python 3.12 --upgrade --no-build "
        "noah-code[mcp,tracing]" in uv_commands
    )
    assert "tool dir --bin" in uv_commands
    assert "tool update-shell" not in uv_commands

    noah_commands = noah_log.read_text().splitlines()
    assert noah_commands == ["daemon restart --if-running", "--version"]

    assert "Verified: noah-code 3.0.0" in result.stdout
    assert "Ready now — run: noah" in result.stdout
    assert "export PATH=" not in result.stdout
    assert "ripgrep" not in result.stdout
    assert "noah doctor" in result.stdout
    assert "--uninstall" in result.stdout


def test_installer_path_missing_updates_shell_prints_export_and_ripgrep_tip(
    tmp_path: Path,
) -> None:
    shim = _make_shim_dir(tmp_path, os_name="Darwin", arch_name="arm64", include_rg=False)
    uv_dir = tmp_path / "uv-bin"
    tool_bin = tmp_path / "not-on-path-bin"
    uv_log = tmp_path / "uv.log"
    noah_log = tmp_path / "noah.log"
    _make_fake_uv(uv_dir, bin_dir=tool_bin, uv_log=uv_log)
    _make_fake_noah(tool_bin, noah_log=noah_log)

    result = _run_installer(tmp_path, path_entries=[uv_dir, shim])
    assert result.returncode == 0, result.stderr

    uv_commands = uv_log.read_text()
    assert "tool update-shell" in uv_commands
    assert f'export PATH="{tool_bin}:$PATH"' in result.stdout
    assert "Ready now — run: noah" not in result.stdout
    assert "ripgrep (rg)" in result.stdout
    assert "noah doctor" in result.stdout
    assert "--uninstall" in result.stdout


def test_installer_intel_macos_auto_omits_mcp_extra(tmp_path: Path) -> None:
    shim = _make_shim_dir(tmp_path, os_name="Darwin", arch_name="x86_64", include_rg=True)
    tool_bin = tmp_path / "tool-bin"
    uv_log = tmp_path / "uv.log"
    noah_log = tmp_path / "noah.log"
    _make_fake_uv(tool_bin, bin_dir=tool_bin, uv_log=uv_log)
    _make_fake_noah(tool_bin, noah_log=noah_log)

    result = _run_installer(tmp_path, path_entries=[tool_bin, shim])
    assert result.returncode == 0, result.stderr

    uv_commands = uv_log.read_text()
    assert (
        "tool install --python-preference managed --python 3.12 --upgrade --no-build "
        "noah-code[tracing]" in uv_commands
    )
    assert "noah-code[mcp,tracing]" not in uv_commands
    assert "Intel macOS (x86_64)" in result.stdout
    assert "cryptography" in result.stdout


def test_installer_intel_macos_respects_explicit_extras_override(tmp_path: Path) -> None:
    shim = _make_shim_dir(tmp_path, os_name="Darwin", arch_name="x86_64", include_rg=True)
    tool_bin = tmp_path / "tool-bin"
    uv_log = tmp_path / "uv.log"
    noah_log = tmp_path / "noah.log"
    _make_fake_uv(tool_bin, bin_dir=tool_bin, uv_log=uv_log)
    _make_fake_noah(tool_bin, noah_log=noah_log)

    result = _run_installer(
        tmp_path,
        path_entries=[tool_bin, shim],
        extra_env={"NOAH_CODE_EXTRAS": "mcp,tracing"},
    )
    assert result.returncode == 0, result.stderr
    assert "noah-code[mcp,tracing]" in uv_log.read_text()
    assert "omitting 'mcp' extra" not in result.stdout


def test_installer_supports_empty_extras_python_and_version_env_overrides(
    tmp_path: Path,
) -> None:
    shim = _make_shim_dir(tmp_path, os_name="Darwin", arch_name="arm64", include_rg=True)
    tool_bin = tmp_path / "tool-bin"
    uv_log = tmp_path / "uv.log"
    noah_log = tmp_path / "noah.log"
    _make_fake_uv(tool_bin, bin_dir=tool_bin, uv_log=uv_log)
    _make_fake_noah(tool_bin, noah_log=noah_log)

    result = _run_installer(
        tmp_path,
        path_entries=[tool_bin, shim],
        extra_env={
            "NOAH_CODE_PYTHON": "3.13",
            "NOAH_CODE_EXTRAS": "",
            "NOAH_CODE_VERSION": "3.0.0",
        },
    )
    assert result.returncode == 0, result.stderr
    assert (
        "tool install --python-preference managed --python 3.13 --upgrade --no-build "
        "noah-code==3.0.0" in uv_log.read_text()
    )


@pytest.mark.parametrize(
    ("env_var", "subdir"),
    [
        ("UV_INSTALL_DIR", "uv-install-dir"),
        ("XDG_BIN_HOME", "xdg-bin-home"),
        ("HOMEBREW_PREFIX", "homebrew/bin"),
    ],
)
def test_installer_find_uv_discovers_custom_and_homebrew_locations(
    tmp_path: Path, env_var: str, subdir: str
) -> None:
    shim = _make_shim_dir(tmp_path, os_name="Darwin", arch_name="arm64", include_rg=True)
    uv_dir = tmp_path / subdir
    tool_bin = tmp_path / "tool-bin"
    uv_log = tmp_path / "uv.log"
    noah_log = tmp_path / "noah.log"
    uv_exe = _make_fake_uv(uv_dir, bin_dir=tool_bin, uv_log=uv_log)
    _make_fake_noah(tool_bin, noah_log=noah_log)

    env_val = str(tmp_path / "homebrew") if env_var == "HOMEBREW_PREFIX" else str(uv_dir)
    result = _run_installer(
        tmp_path,
        path_entries=[tool_bin, shim],
        extra_env={env_var: env_val},
    )
    assert result.returncode == 0, result.stderr
    assert f"Using uv at {uv_exe}" in result.stdout
    assert "tool install" in uv_log.read_text()


def test_installer_find_uv_checks_explicit_override_and_standard_homebrew_paths(
    tmp_path: Path,
) -> None:
    script = INSTALL_SH.read_text()
    assert "/opt/homebrew/bin/uv" in script
    assert "/usr/local/bin/uv" in script

    shim = _make_shim_dir(tmp_path, os_name="Darwin", arch_name="arm64", include_rg=True)
    custom_dir = tmp_path / "explicit-uv"
    tool_bin = tmp_path / "tool-bin"
    uv_log = tmp_path / "uv.log"
    noah_log = tmp_path / "noah.log"
    uv_exe = _make_fake_uv(custom_dir, bin_dir=tool_bin, uv_log=uv_log)
    _make_fake_noah(tool_bin, noah_log=noah_log)

    ok = _run_installer(
        tmp_path,
        path_entries=[tool_bin, shim],
        extra_env={"NOAH_CODE_UV": str(uv_exe)},
    )
    assert ok.returncode == 0, ok.stderr
    assert f"Using uv at {uv_exe}" in ok.stdout

    missing = _run_installer(
        tmp_path,
        path_entries=[shim],
        extra_env={"NOAH_CODE_UV": str(tmp_path / "missing-uv")},
    )
    assert missing.returncode != 0
    assert "NOAH_CODE_UV is not executable" in missing.stderr


def test_installer_uninstall_stops_daemon_and_runs_uv_tool_uninstall(
    tmp_path: Path,
) -> None:
    shim = _make_shim_dir(tmp_path)
    uv_dir = tmp_path / "uv-bin"
    tool_bin = tmp_path / "tool-bin"
    uv_log = tmp_path / "uv.log"
    noah_log = tmp_path / "noah.log"
    _make_fake_uv(uv_dir, bin_dir=tool_bin, uv_log=uv_log)
    _make_fake_noah(tool_bin, noah_log=noah_log)

    result = _run_installer(
        tmp_path,
        args=["--uninstall"],
        path_entries=[uv_dir, shim],
    )
    assert result.returncode == 0, result.stderr
    assert noah_log.read_text().splitlines() == ["daemon stop"]
    assert "tool uninstall noah-code" in uv_log.read_text()
    assert "uninstalled" in result.stdout.lower()


def test_installer_reports_actionable_fallback_on_install_failure(
    tmp_path: Path,
) -> None:
    shim = _make_shim_dir(tmp_path, os_name="Darwin", arch_name="arm64", include_rg=True)
    tool_bin = tmp_path / "tool-bin"
    uv_log = tmp_path / "uv.log"
    _make_fake_uv(tool_bin, bin_dir=tool_bin, uv_log=uv_log, install_fail=True)

    result = _run_installer(tmp_path, path_entries=[tool_bin, shim])
    assert result.returncode != 0
    assert "Troubleshooting:" in result.stderr
    assert '| NOAH_CODE_EXTRAS="" sh' in result.stderr
    assert "| NOAH_CODE_PYTHON=3.13 sh" in result.stderr


def test_installer_fails_if_noah_version_smoke_check_fails(tmp_path: Path) -> None:
    shim = _make_shim_dir(tmp_path, os_name="Darwin", arch_name="arm64", include_rg=True)
    tool_bin = tmp_path / "tool-bin"
    uv_log = tmp_path / "uv.log"
    noah_log = tmp_path / "noah.log"
    _make_fake_uv(tool_bin, bin_dir=tool_bin, uv_log=uv_log)
    _make_fake_noah(tool_bin, noah_log=noah_log, version_fail=True)

    result = _run_installer(tmp_path, path_entries=[tool_bin, shim])
    assert result.returncode != 0
    assert "--version' failed" in result.stderr
