from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from noah_code.approvals import ApprovalBroker, ApprovalChoice
from noah_code.config import PermissionRule
from noah_code.permissions import PermissionEngine
from noah_code.tools import computer_tools
from noah_code.tools.computer_tools import ComputerTools


@pytest.mark.parametrize("flags", [{}, {"auto_approve": True}, {"yolo": True}])
async def test_computer_always_requires_explicit_per_action_approval(monkeypatch, flags):
    engine = PermissionEngine([PermissionRule(action="allow")], **flags)
    prompts = []

    async def handler(request):
        prompts.append(request.decision)
        return ApprovalChoice.SESSION if len(prompts) == 1 else ApprovalChoice.REJECT

    tools = ComputerTools(engine, ApprovalBroker(engine, handler=handler))
    run = Mock(return_value="clicked")
    monkeypatch.setattr(tools._desktop, "run", run)
    assert await tools.click(10, 20) == "clicked"
    with pytest.raises(PermissionError, match="rejected"):
        await tools.click(10, 20)
    assert len(prompts) == 2
    assert all(p.target == "Click at (10, 20)" and not p.remember_pattern for p in prompts)
    assert engine.snapshot_session_rules() == []
    engine.mode = "plan"
    with pytest.raises(PermissionError, match="denied"):
        await tools.screenshot()
    run.assert_called_once_with("click", 10, 20, 1)


async def test_computer_rejects_bad_inputs_before_approval_or_import(monkeypatch):
    engine = PermissionEngine(auto_approve=True)
    tools = ComputerTools(engine, ApprovalBroker(engine))
    run = Mock()
    monkeypatch.setattr(tools._desktop, "run", run)
    with pytest.raises(ValueError):
        await tools.click(-1, 1)
    with pytest.raises(ValueError):
        await tools.scroll(10, 20, True)
    with pytest.raises(ValueError):
        await tools.press("cmd+v")
    with pytest.raises(ValueError):
        await tools.type_text("two\nlines")
    with pytest.raises(PermissionError):
        await tools.screenshot()
    run.assert_not_called()


def test_simulated_capture_scales_to_display_and_checks_bounds(monkeypatch):
    monitor = dict(width=300, height=200, left=-300, top=10)
    capture = SimpleNamespace(
        primary_monitor=monitor, grab=lambda _: SimpleNamespace(size=(600, 400), rgb=b"raw")
    )
    from contextlib import nullcontext

    image = Mock(size=(600, 400))
    image.resize.return_value.save.side_effect = lambda fp, **kw: fp.write(b"jpeg")
    pointer = Mock()
    modules = {
        "mss": SimpleNamespace(MSS=lambda: nullcontext(capture)),
        "PIL.Image": SimpleNamespace(
            frombytes=lambda *a: image, Resampling=SimpleNamespace(LANCZOS=1)
        ),
        "pynput.mouse": SimpleNamespace(
            Controller=lambda: pointer, Button=SimpleNamespace(left="left")
        ),
    }
    monkeypatch.setattr(computer_tools, "import_module", modules.__getitem__)
    desktop = computer_tools._Desktop()
    with pytest.raises(RuntimeError, match="screenshot"):
        desktop.run("click", 1, 2, 1)
    assert desktop.run("screenshot").media_type == "image/jpeg"
    image.resize.assert_called_once_with((300, 200), 1)
    desktop.run("click", 100, 50, 2)
    assert pointer.position == (-200, 60)
    pointer.click.assert_called_once_with("left", 2)
    with pytest.raises(ValueError, match="outside"):
        desktop.run("scroll", 300, 50, 1)
    monitor["width"] = 301
    with pytest.raises(RuntimeError, match="screenshot"):
        desktop.run("click", 100, 50, 1)


def test_desktop_opt_in_is_local_to_one_invocation(monkeypatch):
    from noah_code.cli import _local_mode_requested
    from noah_code.daemon_paths import sanitized_daemon_env

    monkeypatch.setenv("NOAH_CODE_COMPUTER", "1")
    assert _local_mode_requested(False)
    assert "NOAH_CODE_COMPUTER" not in sanitized_daemon_env()
