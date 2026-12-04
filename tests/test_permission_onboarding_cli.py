"""Default auto mode launches without blocking permission prompts while preserving explicit overrides."""

from __future__ import annotations

import tomllib
from pathlib import Path
from unittest.mock import AsyncMock

import click
import pytest
from click.testing import CliRunner

from noah_code.cli import _configure_first_run_permissions, cli_group, interactive_cmd
from noah_code.host import HostResult


@pytest.fixture
def setup_launch(tmp_path: Path, monkeypatch):
    config_path = tmp_path / "user.toml"
    config_path.write_text('model = "test-alias"\n')
    monkeypatch.setenv("NOAH_CODE_CONFIG", str(config_path))
    monkeypatch.setenv("NOAH_CODE_SESSION_DIR", str(tmp_path / "sessions"))
    monkeypatch.delenv("NOAH_CODE_AUTO", raising=False)
    monkeypatch.setattr("noah_code.cli._maybe_auto_update", AsyncMock(return_value=False))
    monkeypatch.setattr("noah_code.cli._maybe_update_notice", AsyncMock())
    launches = []

    class Host:
        def __init__(self, workspace, config, **kwargs):
            self.config = config
            self.frontend = None
            self.options = {}
            launches.append(self)

        async def run_interactive(self):
            self.frontend = "console"
            return 0

        async def run_tui(self, **options):
            self.frontend = "tui"
            self.options = options
            return 0

        async def run_once(self, prompt):
            self.frontend = "run"
            return HostResult(0, "done", status="completed")

        async def close(self):
            pass

    monkeypatch.setattr("noah_code.cli.AgentHost", Host)
    return config_path, launches


@pytest.mark.parametrize("explicit_console", [True, False])
def test_console_defaults_to_auto_without_blocking_prompt(
    setup_launch, tmp_path, explicit_console,
):
    config_path, launches = setup_launch
    if not explicit_console:
        with config_path.open("a") as stream:
            stream.write('[ui]\nfrontend = "console"\n')
    before = config_path.read_bytes()
    arguments = [str(tmp_path), *(["--console"] if explicit_console else [])]
    result = CliRunner().invoke(interactive_cmd, arguments)
    assert result.exit_code == 0, result.output
    assert "Default permission mode" not in result.output
    assert launches[-1].frontend == "console"
    assert launches[-1].config.auto_approve is True
    assert launches[-1].config.yolo is False
    assert config_path.read_bytes() == before


@pytest.mark.parametrize("options", [[], ["--model", "explicit-alias"]])
def test_tui_defaults_to_auto_without_permission_setup_gate(setup_launch, tmp_path, options):
    config_path, launches = setup_launch
    before = config_path.read_bytes()
    result = CliRunner().invoke(interactive_cmd, [str(tmp_path), *options])
    assert result.exit_code == 0, result.output
    assert launches[-1].frontend == "tui"
    assert launches[-1].options["permission_setup_required"] is False
    assert launches[-1].config.auto_approve is True
    assert launches[-1].config.yolo is False
    assert config_path.read_bytes() == before


@pytest.mark.parametrize("console_flag", [[], ["--console"]])
def test_saved_auto_approve_false_restores_normal_mode(setup_launch, tmp_path, console_flag):
    config_path, launches = setup_launch
    config_path.write_text('model = "test-alias"\nauto_approve = false\n')
    result = CliRunner().invoke(interactive_cmd, [*console_flag, str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "Default permission mode" not in result.output
    assert launches[-1].config.auto_approve is False
    assert launches[-1].config.yolo is False
    if not console_flag:
        assert launches[-1].options["permission_setup_required"] is False


@pytest.mark.parametrize("mode", ["normal", "auto", "yolo"])
def test_permission_helper_defaults_to_auto_and_persists_explicit_choice(
    setup_launch, mode,
):
    config_path, _launches = setup_launch

    @click.command()
    def cmd() -> None:
        _configure_first_run_permissions()

    result = CliRunner().invoke(cmd, input=f"{mode}\n")
    assert result.exit_code == 0, result.output
    assert "Auto (recommended)" in result.output
    assert "Normal (recommended)" not in result.output
    assert "block interpreters" in result.output
    assert "Skip permission checks and approval prompts" in result.output
    saved = tomllib.loads(config_path.read_text())
    assert saved["auto_approve"] is (mode == "auto")
    assert saved["yolo"] is (mode == "yolo")


def test_permission_helper_enter_defaults_to_auto_and_cancel_writes_nothing(setup_launch):
    config_path, _launches = setup_launch
    before = config_path.read_bytes()

    @click.command()
    def cmd() -> None:
        _configure_first_run_permissions()

    cancelled = CliRunner().invoke(cmd, input="\x03")
    assert cancelled.exit_code != 0
    assert config_path.read_bytes() == before

    defaulted = CliRunner().invoke(cmd, input="\n")
    assert defaulted.exit_code == 0, defaulted.output
    saved = tomllib.loads(config_path.read_text())
    assert saved["auto_approve"] is True
    assert saved["yolo"] is False


@pytest.mark.parametrize(
    ("flags", "expected"),
    [(["--permissions", "normal"], (False, False)),
     (["--permissions", "auto"], (True, False)),
     (["--permissions", "yolo"], (False, True)),
     (["--auto"], (True, False)), (["--yolo"], (False, True))],
)
def test_launch_flags_override_saved_yolo_without_changing_default(
    setup_launch, tmp_path, flags, expected,
):
    config_path, launches = setup_launch
    config_path.write_text('model = "test-alias"\nyolo = true\n')
    before = config_path.read_bytes()
    result = CliRunner().invoke(interactive_cmd, ["--console", str(tmp_path), *flags])
    assert result.exit_code == 0, result.output
    assert (launches[-1].config.auto_approve, launches[-1].config.yolo) == expected
    assert "Default permission mode" not in result.output
    assert config_path.read_bytes() == before


@pytest.mark.parametrize("flags", [["--auto", "--yolo"], ["--yolo", "--permissions", "normal"]])
def test_conflicting_modes_fail_before_startup(setup_launch, tmp_path, flags):
    config_path, launches = setup_launch
    before = config_path.read_bytes()
    result = CliRunner().invoke(interactive_cmd, [str(tmp_path), *flags])
    assert result.exit_code == 2
    assert "Choose only one" in result.output
    assert not launches and config_path.read_bytes() == before


def test_unattended_run_defaults_to_auto_without_prompt_or_saving(setup_launch, tmp_path):
    config_path, launches = setup_launch
    before = config_path.read_bytes()
    result = CliRunner().invoke(cli_group, ["run", "Explain the code", str(tmp_path), "--json"])
    assert result.exit_code == 0, result.output
    assert launches[-1].frontend == "run"
    assert launches[-1].config.auto_approve is True
    assert launches[-1].config.yolo is False
    assert "Default permission mode" not in result.output
    assert config_path.read_bytes() == before


@pytest.mark.parametrize("setting", ["true", "false", "0"])
def test_environment_mode_skips_setup_and_can_restore_normal(
    setup_launch, tmp_path, monkeypatch, setting
):
    config_path, launches = setup_launch
    config_path.write_text('model = "test-alias"\nyolo = true\n')
    before = config_path.read_bytes()
    monkeypatch.setenv("NOAH_CODE_AUTO", setting)
    result = CliRunner().invoke(interactive_cmd, [str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert launches[-1].options["permission_setup_required"] is False
    assert launches[-1].config.auto_approve is (setting == "true")
    assert launches[-1].config.yolo is False
    assert config_path.read_bytes() == before


def test_cli_permission_choice_overrides_environment_mode(setup_launch, tmp_path, monkeypatch):
    _config_path, launches = setup_launch
    monkeypatch.setenv("NOAH_CODE_AUTO", "true")
    result = CliRunner().invoke(interactive_cmd, ["--permissions", "yolo", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert launches[-1].config.yolo is True
    assert launches[-1].config.auto_approve is False
