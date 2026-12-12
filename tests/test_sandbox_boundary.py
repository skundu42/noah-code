"""Comprehensive sandbox boundary codec, implicit-return, parity, and confinement tests."""

from __future__ import annotations

import asyncio
import dataclasses
import datetime
import decimal
import enum
import pathlib
import pickle
import platform
import sqlite3
import subprocess
import types
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import msgpack
import pytest
from nooa.errors import RestrictedCodeError
from nooa.events import ExecutionResult
from nooa.interactive import Done, NeedInput, Waiting
from nooa.media import Image
from nooa.runtime.code_validator import validate_code
from nooa.runtime.restrictions import RestrictionsConfig
from nooa.runtime.sandbox import serialization, wire
from nooa.runtime.sandbox.config import SandboxConfig
from nooa.runtime.sandbox.errors import CellSerializationError, SandboxUnavailable
from nooa.storage.snapshot_vars import SnapshotVars
from nooa.strategies.codeact import _ReturnResultSignal
from nooa.strategies.current_call import CurrentCall
from nooa.tools.shell_tools import FileWrite, Match, ShellResult
from nooa.tools.todo import Todo, TodoComment
from nooa.unifiedllm import FakeLLMClient

from noah_code import nooa_compat
from noah_code.agent import (
    SANDBOX_ENV_ALLOWLIST,
    CodingAgent,
    _codeact_config,
    _interpreter_read_rules,
    _MacOSPermissionSandboxedExecutor,
    _PermissionCodeActStrategy,
    _PermissionSandboxedExecutor,
    _sandbox_codec_types,
    _spawn_safe_framework_builtins,
    _spawn_safe_local_agent,
)
from noah_code.config import NoahCodeConfig, load_config
from noah_code.llm_replies import _KNOWN_NESTED_SKILL_PATHS
from noah_code.macos_sandbox import build_macos_profile, build_macos_workspace_command_profile
from noah_code.tools.workspace_tools import SearchResult, WorkspaceMatch, WorkspaceText
from noah_code.workspace import Workspace

_SANDBOX_TEST_TIMEOUT = 15.0


class _ColorStrEnum(enum.StrEnum):
    RED = "red"
    BLUE = "blue"


class _PriorityIntEnum(enum.IntEnum):
    LOW = 1
    HIGH = 9


class _CustomStr(str):
    pass


class _SelfReturningStr(str):
    def __str__(self) -> str:
        return self


class _CustomInt(int):
    pass


class _CustomFloat(float):
    pass


class _CustomBytes(bytes):
    pass


class _CustomList(list):
    pass


@dataclasses.dataclass
class _UndeclaredDataclass:
    name: str
    count: int


def _make_real_executor(
    agent: Any,
    *,
    framework_builtins: dict[str, Any] | None = None,
    restrictions: RestrictionsConfig | None = None,
    max_media_attachments: int | None = None,
) -> _PermissionSandboxedExecutor:
    sandbox_cfg = SandboxConfig(
        filesystem=True,
        workspace=None,
        allow=_interpreter_read_rules(),
        system_paths=False,
        network=False,
        env_allowlist=SANDBOX_ENV_ALLOWLIST,
        max_memory_mb=512,
        max_cpu_seconds=15,
        require=True,
    )
    if platform.system() == "Darwin":
        return _MacOSPermissionSandboxedExecutor(
            agent,
            sandbox_cfg,
            cell_timeout=_SANDBOX_TEST_TIMEOUT,
            framework_builtins=framework_builtins,
            restrictions=restrictions or RestrictionsConfig(),
            max_media_attachments=max_media_attachments,
        )
    if platform.system() == "Linux":
        try:
            return _PermissionSandboxedExecutor(
                agent,
                sandbox_cfg,
                cell_timeout=_SANDBOX_TEST_TIMEOUT,
                framework_builtins=framework_builtins,
                restrictions=restrictions or RestrictionsConfig(),
                max_media_attachments=max_media_attachments,
            )
        except SandboxUnavailable as exc:
            pytest.skip(f"Linux Landlock/seccomp sandbox unavailable: {exc}")
    pytest.skip(f"native sandbox unsupported on {platform.system()}")


# ---------------------------------------------------------------------------
# 1. Codec unit tests (all OSes)
# ---------------------------------------------------------------------------


def test_codec_round_trips_all_noah_tool_types_and_value_types(tmp_path: Path) -> None:
    resolved_file = str((tmp_path / "demo.py").resolve())
    types_map = _sandbox_codec_types(SimpleNamespace())
    types_map[wire.type_key(_ColorStrEnum)] = _ColorStrEnum
    types_map[wire.type_key(_PriorityIntEnum)] = _PriorityIntEnum
    codec = wire.Codec(types_map)

    # WorkspaceText
    wt = WorkspaceText("hello\nworld")
    wt_out = codec.loads(codec.dumps(wt))
    assert type(wt_out) is WorkspaceText
    assert wt_out == "hello\nworld"
    assert wt_out.text == "hello\nworld"
    assert wt_out.content == "hello\nworld"

    # FileWrite and list[FileWrite]
    fw1 = FileWrite("a.py", "Wrote a.py", diff="+a\n", new_text="a = 1\n")
    fw2 = FileWrite("b.py", "Wrote b.py", diff="+b\n", new_text="b = 2\n")
    fw_out = codec.loads(codec.dumps([fw1, fw2]))
    assert len(fw_out) == 2
    assert all(type(item) is FileWrite for item in fw_out)
    assert (fw_out[0].path, fw_out[0].message, fw_out[0].diff, fw_out[0].new_text) == (
        "a.py",
        "Wrote a.py",
        "+a\n",
        "a = 1\n",
    )

    # FileWrite / Match / ShellResult carrying primitive or list subclasses in their fields
    fw_wt = FileWrite(
        _CustomStr("copy.txt"),
        _CustomStr("Wrote copy.txt"),
        diff=WorkspaceText("+hello\n"),
        new_text=WorkspaceText("hello\nworld"),
    )
    fw_wt_out = codec.loads(codec.dumps(fw_wt))
    assert type(fw_wt_out) is FileWrite
    assert type(fw_wt_out.new_text) is str and fw_wt_out.new_text == "hello\nworld"
    assert type(fw_wt_out.diff) is str and fw_wt_out.diff == "+hello\n"

    fw_sh = FileWrite(
        "sh.txt",
        "Wrote sh.txt",
        diff="",
        new_text=ShellResult("shell-out\n"),
    )
    fw_sh_out = codec.loads(codec.dumps(fw_sh))
    assert type(fw_sh_out) is FileWrite
    assert type(fw_sh_out.new_text) is str and fw_sh_out.new_text == "shell-out\n"

    sub_match = Match(
        _CustomStr("demo.py"),
        _CustomInt(1),
        _CustomInt(2),
        WorkspaceText("a\nb\n"),
        resolved_path=_CustomStr(resolved_file),
    )
    sub_match_out = codec.loads(codec.dumps(sub_match))
    assert type(sub_match_out) is Match
    assert (sub_match_out.path, sub_match_out.start, sub_match_out.end, sub_match_out.text) == (
        "demo.py",
        1,
        2,
        "a\nb\n",
    )

    sub_sr = ShellResult(
        WorkspaceText("sub-out\n"),
        _CustomStr("sub-err\n"),
        returncode=_CustomInt(0),
        matches=_CustomList([sub_match]),
        timed_out=False,
        timeout_seconds=_CustomFloat(3.5),
    )
    sub_sr_out = codec.loads(codec.dumps(sub_sr))
    assert type(sub_sr_out) is ShellResult
    assert (sub_sr_out.stdout, sub_sr_out.stderr, sub_sr_out.returncode) == (
        "sub-out\n",
        "sub-err\n",
        0,
    )
    assert sub_sr_out.timeout_seconds == 3.5
    assert sub_sr_out.matches is not None and len(sub_sr_out.matches) == 1
    assert type(sub_sr_out.matches[0]) is Match

    # WorkspaceMatch & sliced Match
    wm = WorkspaceMatch("demo.py", 1, 3, "line1\nline2\nline3\n", resolved_path=resolved_file)
    wm_out = codec.loads(codec.dumps(wm))
    assert type(wm_out) is WorkspaceMatch
    assert (wm_out.path, wm_out.start, wm_out.end, wm_out.text, wm_out.resolved_path) == (
        "demo.py",
        1,
        3,
        "line1\nline2\nline3\n",
        resolved_file,
    )
    assert wm_out.content == "line1\nline2\nline3\n"
    assert wm_out.file == "demo.py"

    sliced = wm[1:2]
    assert type(sliced) is Match
    sliced_out = codec.loads(codec.dumps(sliced))
    assert type(sliced_out) is Match
    assert (sliced_out.start, sliced_out.end, sliced_out.text, sliced_out.resolved_path) == (
        1,
        2,
        "line1\nline2\n",
        resolved_file,
    )

    # ShellResult & SearchResult (with WorkspaceMatch entries)
    sr = ShellResult(
        "ok\n",
        "warn\n",
        returncode=0,
        matches=[sliced],
        timed_out=True,
        timeout_seconds=12.5,
    )
    sr_out = codec.loads(codec.dumps(sr))
    assert type(sr_out) is ShellResult
    assert (sr_out.stdout, sr_out.stderr, sr_out.returncode, sr_out.timed_out) == (
        "ok\n",
        "warn\n",
        0,
        True,
    )
    assert sr_out.timeout_seconds == 12.5
    assert sr_out.matches is not None and len(sr_out.matches) == 1
    assert type(sr_out.matches[0]) is Match

    search = SearchResult("demo.py:1:line1\n", "", returncode=0, matches=[wm])
    search_out = codec.loads(codec.dumps(search))
    assert type(search_out) is SearchResult
    assert len(search_out) == 1
    assert type(search_out[0]) is WorkspaceMatch
    assert search_out[0].text == wm.text

    # Todo (with populated SnapshotVars + TodoComment) & standalone TodoComment
    comment = TodoComment(body="verified fix")
    todo = Todo(
        title="Ship codec",
        description="Handle SnapshotVars",
        vars={"step": 2, "nested": {"ok": True}},
        comments=[comment],
    )
    todo_out = codec.loads(codec.dumps(todo))
    assert isinstance(todo_out, Todo)
    assert isinstance(todo_out.vars, SnapshotVars)
    assert dict(todo_out.vars) == {"step": 2, "nested": {"ok": True}}
    assert len(todo_out.comments) == 1
    assert isinstance(todo_out.comments[0], TodoComment)
    assert todo_out.comments[0].body == "verified fix"

    comment_out = codec.loads(codec.dumps(comment))
    assert isinstance(comment_out, TodoComment)
    assert comment_out.body == "verified fix"

    # Media Image
    png_url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a8X8AAAAASUVORK5CYII="
    img = Image(png_url, "image/png")
    img_out = codec.loads(codec.dumps(img))
    assert isinstance(img_out, Image)
    assert img_out.data_url == png_url

    # Enums stay Enums (StrEnum / IntEnum)
    assert codec.loads(codec.dumps(_ColorStrEnum.RED)) is _ColorStrEnum.RED
    assert codec.loads(codec.dumps(_PriorityIntEnum.HIGH)) is _PriorityIntEnum.HIGH

    # Custom primitive subclasses & buffer views coerce cleanly to base primitives
    assert codec.loads(codec.dumps(_CustomStr("abc"))) == "abc"
    assert type(codec.loads(codec.dumps(_SelfReturningStr("loop")))) is str
    assert codec.loads(codec.dumps(_CustomInt(42))) == 42
    assert codec.loads(codec.dumps(_CustomFloat(3.25))) == 3.25
    assert codec.loads(codec.dumps(_CustomBytes(b"raw"))) == b"raw"
    assert codec.loads(codec.dumps(bytearray(b"buf"))) == b"buf"
    assert codec.loads(codec.dumps(memoryview(b"mem"))) == b"mem"

    # Non-dict Mappings (MappingProxyType & SnapshotVars)
    proxy_map = types.MappingProxyType({"k": [1, 2], "wt": WorkspaceText("inner")})
    proxy_out = codec.loads(codec.dumps(proxy_map))
    assert proxy_out == {"k": [1, 2], "wt": WorkspaceText("inner")}
    assert type(proxy_out["wt"]) is WorkspaceText

    sv = SnapshotVars.from_data({"x": 10})
    assert codec.loads(codec.dumps(sv)) == {"x": 10}

    # Standard NOOA value types
    now = datetime.datetime(2026, 12, 4, 12, 30, 0, tzinfo=datetime.UTC)
    sample_uuid = uuid.uuid4()
    values: dict[str, Any] = {
        "path": pathlib.Path("/tmp/example.py"),
        "dt": now,
        "dec": decimal.Decimal("12.345"),
        "uid": sample_uuid,
        "set": {1, 2, 3},
        "tuple": ("a", 1),
        "fset": frozenset({"x", "y"}),
    }
    decoded = codec.loads(codec.dumps(values))
    assert decoded == values


def test_codec_rejects_forged_exttypes_disallowed_classes_and_pickle_payloads(
    tmp_path: Path,
) -> None:
    codec = wire.Codec(_sandbox_codec_types(SimpleNamespace()))
    abs_path = str((tmp_path / "ok.py").resolve())

    def pack_ext(code: int, payload: Any) -> bytes:
        return msgpack.packb(msgpack.ExtType(code, codec.dumps(payload)), strict_types=True)

    forged_payloads = [
        # ExtType 100 (Match): wrong length, unknown class, bool line nums, relative/NUL path
        pack_ext(100, ["nooa.tools.shell_tools:Match", "a.py"]),
        pack_ext(100, ["builtins:object", "a.py", 1, 2, "x", abs_path]),
        pack_ext(100, ["os:system", "a.py", 1, 2, "x", abs_path]),
        pack_ext(100, ["nooa.tools.shell_tools:Match", "a.py", True, 2, "x", abs_path]),
        pack_ext(100, ["nooa.tools.shell_tools:Match", "a.py", 1, False, "x", abs_path]),
        pack_ext(100, ["nooa.tools.shell_tools:Match", 123, 1, 2, "x", abs_path]),
        pack_ext(100, ["nooa.tools.shell_tools:Match", "a.py", 1, 2, "x", "relative/a.py"]),
        pack_ext(100, ["nooa.tools.shell_tools:Match", "a.py", 1, 2, "x", "/tmp/bad\x00.py"]),
        # ExtType 101 (FileWrite): wrong length, non-str fields
        pack_ext(101, ["a.py", "ok"]),
        pack_ext(101, ["a.py", 123, "", ""]),
        pack_ext(101, ["a.py", "ok", None, ""]),
        # ExtType 102 (ShellResult): wrong length, unknown class, bool returncode, bad matches/timeout
        pack_ext(102, ["nooa.tools.shell_tools:ShellResult", "out"]),
        pack_ext(102, ["builtins:str", "out", "", 0, None, False, None]),
        pack_ext(102, ["nooa.tools.shell_tools:ShellResult", "out", "", True, None, False, None]),
        pack_ext(102, ["nooa.tools.shell_tools:ShellResult", "out", "", 0, None, 1, None]),
        pack_ext(102, ["nooa.tools.shell_tools:ShellResult", "out", "", 0, None, False, True]),
        pack_ext(102, ["nooa.tools.shell_tools:ShellResult", "out", "", 0, ["not-a-match"], False, None]),
        # ExtType 103 (WorkspaceText): non-str payloads
        pack_ext(103, 42),
        pack_ext(103, ["not-str"]),
        pack_ext(103, None),
        # Disallowed classes via NOOA's _MODEL / _DATACLASS tags
        pack_ext(wire._MODEL, ["builtins:object", {}]),
        pack_ext(wire._DATACLASS, [wire.type_key(_UndeclaredDataclass), {"name": "a", "count": 1}]),
        # Truncated / corrupt msgpack
        b"\xc7\x10\x64\x00",
    ]
    for raw in forged_payloads:
        with pytest.raises(CellSerializationError):
            codec.loads(raw)

    # Confirm pickle payloads NEVER unpickle or trigger __reduce__
    exploded = False

    class _Boom:
        def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
            nonlocal exploded
            return (eval, ("1/0",))

    pickled = pickle.dumps(_Boom())
    with pytest.raises(CellSerializationError):
        codec.loads(pickled)
    assert exploded is False


def test_implicit_return_fallback_and_strict_explicit_paths() -> None:
    codec = wire.Codec(_sandbox_codec_types(SimpleNamespace()))
    nooa_compat.set_sandbox_allowed_type_keys(codec.types.keys())
    try:
        # Implicit bare expression with undeclared dataclass degrades cleanly in worker
        undeclared = _UndeclaredDataclass(name="node", count=7)
        implicit = ExecutionResult(
            stdout="printed\n",
            returned_value=undeclared,
            explicit_return=False,
        )
        dto = serialization.result_to_dto(implicit)
        assert dto.error is None
        assert dto.has_return is True
        assert dto.explicit_return is False
        reconstructed = serialization.dto_to_result(dto, codec=codec)
        assert reconstructed.error is None
        assert reconstructed.stdout == "printed\n"
        assert "node" in str(reconstructed.returned_value)
        assert "7" in str(reconstructed.returned_value)

        # Parent dto_to_result defense-in-depth if an unregistered dataclass bypassed worker check
        raw_dataclass_bytes = wire.Codec().dumps(undeclared)
        bypassed_dto = serialization.ResultDTO(
            returned_value=raw_dataclass_bytes,
            has_return=True,
            explicit_return=False,
        )
        safe_res = serialization.dto_to_result(bypassed_dto, codec=codec)
        assert safe_res.error is None
        assert "omitted" in str(safe_res.returned_value)

        # Explicit return of unregistered dataclass MUST remain strict!
        strict_dto = serialization.ResultDTO(
            returned_value=raw_dataclass_bytes,
            has_return=True,
            explicit_return=True,
        )
        strict_res = serialization.dto_to_result(strict_dto, codec=codec)
        assert isinstance(strict_res.error, CellSerializationError)

        # Signal (return_result) with non-wire object MUST remain strict!
        bad_signal = ExecutionResult(
            signal=_ReturnResultSignal(result={"result": object()}),
        )
        bad_sig_dto = serialization.result_to_dto(bad_signal)
        assert bad_sig_dto.error is not None
        assert bad_sig_dto.error.type_name == "CellSerializationError"
    finally:
        nooa_compat.set_sandbox_allowed_type_keys(None)


# ---------------------------------------------------------------------------
# 2. Allowlist, validator hints, imports, CurrentCall, worktree profile (all OSes)
# ---------------------------------------------------------------------------


def test_broker_allowlist_readonly_guards_and_llm_replies_parity() -> None:
    exact = _PermissionSandboxedExecutor._EXACT_PATHS
    value_paths = _PermissionSandboxedExecutor._VALUE_PATHS
    assert exact - value_paths == _KNOWN_NESTED_SKILL_PATHS

    for path in (
        ("todos", "activate"),
        ("todos", "deactivate"),
        ("todos", "active"),
        ("todos", "complete"),
        ("todos", "clear_done"),
        ("ask", "questions"),
        ("lsp", "call_hierarchy"),
        ("lsp", "code_actions"),
        ("lsp", "incoming_calls"),
        ("lsp", "outgoing_calls"),
        ("lsp", "rename_apply"),
        ("lsp", "status"),
        ("lsp", "type_definition"),
    ):
        assert _PermissionSandboxedExecutor._path_allowed(path), path

    assert ("lsp", "rename_apply") in _PermissionSandboxedExecutor._READONLY_BLOCKED_PATHS
    for readonly_lsp_op in (
        ("lsp", "code_actions"),
        ("lsp", "incoming_calls"),
        ("lsp", "outgoing_calls"),
        ("lsp", "status"),
        ("lsp", "type_definition"),
    ):
        assert readonly_lsp_op not in _PermissionSandboxedExecutor._READONLY_BLOCKED_PATHS

    readonly_exec = object.__new__(_PermissionSandboxedExecutor)
    readonly_exec._agent = SimpleNamespace(_readonly=True, _sandbox_approved_roots=set())
    assert readonly_exec._approved_path(("lsp", "rename_apply")) is False
    assert readonly_exec._approved_path(("lsp", "call_hierarchy")) is True
    assert readonly_exec._approved_path(("lsp", "type_definition")) is True
    assert readonly_exec._approved_path(("lsp", "incoming_calls")) is True
    assert readonly_exec._approved_path(("lsp", "outgoing_calls")) is True
    assert readonly_exec._approved_path(("lsp", "code_actions")) is True
    assert readonly_exec._approved_path(("lsp", "status")) is True


@pytest.mark.asyncio
async def test_coding_agent_wires_extended_lsp_config(tmp_path: Path) -> None:
    from noah_code.workspace import Workspace

    cfg = load_config(
        tmp_path,
        cli_overrides={
            "session_dir": str(tmp_path / "sessions"),
            "lsp": {
                "post_edit_diagnostics": False,
                "post_edit_timeout_seconds": 2.5,
                "use_project_binaries": False,
                "max_clients": 6,
                "disabled_languages": ["YAML", "go"],
            },
        },
    )
    agent = CodingAgent(Workspace(root=tmp_path.resolve()), cfg)
    try:
        assert agent.lsp._post_edit_diagnostics is False
        assert agent.lsp._post_edit_timeout == pytest.approx(2.5)
        assert agent.lsp._use_project_binaries is False
        assert agent.lsp._max_clients == 6
        assert agent.lsp._disabled_languages == frozenset({"yaml", "go"})
    finally:
        await agent.close_tools()


def test_validator_unblocks_pure_stdlib_and_gives_actionable_fix_hints(tmp_path: Path) -> None:
    cfg = _codeact_config(load_config(tmp_path))
    stub_agent = object.__new__(CodingAgent)

    # Pure in-memory stdlib modules must be allowed
    for allowed_code in (
        "import urllib.parse\nu = urllib.parse.urlparse('https://example.com/a')",
        "from http import HTTPStatus\ns = HTTPStatus.OK",
    ):
        validate_code(
            allowed_code,
            agent_class=CodingAgent,
            agent=stub_agent,
            restricted_imports=cfg.restrictions.restricted_imports,
            blocked_modules=cfg.restrictions.blocked_modules,
        )

    # Network & host modules stay blocked with actionable Fix: hints
    cases = [
        ("import glob", ("Fix:", "self.ws.list", "self.ws.read")),
        ("import os", ("Fix:", "self.ws.list", "self.ws.run(cmd)")),
        ("import pathlib", ("Fix:", "self.ws.read")),
        ("import shutil", ("Fix:", "self.ws.edit")),
        ("import requests", ("Fix:", "self.web.fetch")),
        ("import noah_code", ("Fix:", "self.tools.list()")),
        ("import urllib.request", ("Fix:", "self.web.fetch", "await self.ws.run(cmd)")),
        ("import http.client", ("Fix:", "self.web.fetch", "await self.ws.run(cmd)")),
    ]
    for snippet, needles in cases:
        with pytest.raises(RestrictedCodeError) as exc_info:
            validate_code(
                snippet,
                agent_class=CodingAgent,
                agent=stub_agent,
                restricted_imports=cfg.restrictions.restricted_imports,
                blocked_modules=cfg.restrictions.blocked_modules,
            )
        msg = str(exc_info.value)
        for needle in needles:
            assert needle in msg, (snippet, needle, msg)
        assert "self.shell.run" not in msg


@pytest.mark.asyncio
async def test_sandbox_context_message_reflects_wire_codec(tmp_path: Path) -> None:
    cfg = _codeact_config(load_config(tmp_path))
    strat = _PermissionCodeActStrategy(config=cfg)
    text = await strat.sandbox_context(SimpleNamespace())
    assert "Returned values must be picklable." not in text
    assert "Tool outputs and JSON-like values cross the sandbox cleanly" in text


def test_spawn_safe_helpers_preserve_current_call_and_skill_stubs(tmp_path: Path) -> None:
    conn = sqlite3.connect(":memory:")
    try:
        call = CurrentCall.from_method(
            CodingAgent.handle,
            kwargs={"notification": {"user_messages": ["hello"]}},
        )
        call.execution_locals = {"Out": SimpleNamespace(db=conn)}
        call.session_locals = {"live_conn": conn}

        safe = _spawn_safe_framework_builtins({"_call": call})
        assert "_call" in safe
        preserved = safe["_call"]
        assert isinstance(preserved, CurrentCall)
        assert preserved.return_type == call.return_type
        assert preserved.method_name == "handle"
        assert preserved.execution_locals == {}
        assert preserved.session_locals == {}
        assert preserved.kwargs == {"notification": {"user_messages": ["hello"]}}
    finally:
        conn.close()

    agent = CodingAgent(
        Workspace(root=tmp_path.resolve()),
        NoahCodeConfig(session_dir=tmp_path / "sessions"),
        llm=FakeLLMClient(),
    )
    stub = _spawn_safe_local_agent(agent)
    assert type(stub) is CodingAgent
    assert hasattr(stub, "ws")
    assert hasattr(stub, "todos")
    assert hasattr(stub, "tools")
    assert stub.ws.__dict__ == {}
    assert not hasattr(stub, "_shell")
    assert not hasattr(stub, "_approvals")


def test_macos_seatbelt_profiles_include_zoneinfo_and_linked_worktree_dirs(tmp_path: Path) -> None:
    if Path("/usr/share/zoneinfo").exists():
        worker_profile = build_macos_profile([])
        assert '(subpath "/usr/share/zoneinfo")' in worker_profile

    # Real linked git worktree
    main_repo = tmp_path / "main-repo"
    main_repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=main_repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=main_repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=main_repo, check=True)
    (main_repo / "README.md").write_text("hi\n")
    subprocess.run(["git", "add", "."], cwd=main_repo, check=True)
    subprocess.run(
        ["git", "-c", "commit.gpgsign=false", "commit", "-qm", "init"],
        cwd=main_repo,
        check=True,
    )
    worktree = tmp_path / "linked-wt"
    subprocess.run(
        ["git", "worktree", "add", "-q", "-b", "wt-branch", str(worktree)],
        cwd=main_repo,
        check=True,
    )

    cmd_profile = build_macos_workspace_command_profile(worktree)
    expected_gitdir = (main_repo / ".git" / "worktrees" / "linked-wt").resolve()
    expected_commondir = (main_repo / ".git").resolve()
    assert f'(subpath "{expected_gitdir}")' in cmd_profile
    assert f'(subpath "{expected_commondir}")' in cmd_profile

    # Malicious .git file pointing at $HOME must NOT widen write_roots
    evil_ws = tmp_path / "evil-ws"
    evil_ws.mkdir()
    (evil_ws / ".git").write_text(f"gitdir: {Path.home()}\n")
    evil_profile = build_macos_workspace_command_profile(evil_ws)
    write_section = evil_profile.split("(allow file-write*")[1].split("(allow file-ioctl")[0]
    assert f'(subpath "{Path.home().resolve()}")' not in write_section


# ---------------------------------------------------------------------------
# 3. Real sandbox worker end-to-end tests (macOS Seatbelt / Linux Landlock)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_real_sandbox_worker_end_to_end_tool_returns_edits_todos_and_fallbacks(
    tmp_path: Path,
) -> None:
    (tmp_path / "app.py").write_text("line1 = 'alpha'\nline2 = 'beta'\nline3 = 'gamma'\n")
    workspace = Workspace(root=tmp_path.resolve())
    config = NoahCodeConfig(
        session_dir=tmp_path / "sessions",
        auto_approve=True,
    )
    agent = CodingAgent(workspace, config, llm=FakeLLMClient())
    codeact_cfg = _codeact_config(config)

    # Attach an unpicklable execution_locals entry onto a real CurrentCall (mirrors CodeAct)
    conn = sqlite3.connect(":memory:")
    real_call = CurrentCall.from_method(
        CodingAgent.handle,
        kwargs={"notification": {"user_messages": ["test"]}},
    )
    real_call.execution_locals = {"Out": SimpleNamespace(db=conn)}

    png_url = (
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a8X8AAAAASUVORK5CYII="
    )

    def emit_brokered_image() -> str:
        from nooa.runtime.media_capture import show

        show(Image(png_url, "image/png"))
        return "brokered-ok"

    agent.media_probe = SimpleNamespace(emit=emit_brokered_image)  # type: ignore[attr-defined]
    agent._sandbox_approved_roots.add("media_probe")

    executor = _make_real_executor(
        agent,
        framework_builtins={
            "Done": Done,
            "NeedInput": NeedInput,
            "Waiting": Waiting,
            "_call": real_call,
        },
        restrictions=codeact_cfg.restrictions,
    )
    try:
        legacy = await executor.run_cell('files = await self.ws.list(pat="*")\nprint(files)')
        assert legacy.error is None, legacy.error
        assert "app.py" in legacy.stdout

        # 1. Bare last-expression returns for every previously broken Noah tool
        r_inspect = await executor.run_cell("await self.ws.inspect(files=['app.py'])")
        assert r_inspect.error is None, r_inspect.error
        assert isinstance(r_inspect.returned_value, WorkspaceText)
        assert "alpha" in r_inspect.returned_value

        r_edit = await executor.run_cell(
            "await self.ws.edit('app.py', \"line1 = 'alpha'\", \"line1 = 'ALPHA'\")"
        )
        assert r_edit.error is None, r_edit.error
        assert isinstance(r_edit.returned_value, FileWrite)
        assert r_edit.returned_value.path == "app.py"

        r_gather = await executor.run_cell(
            "await asyncio.gather("
            "self.ws.write('g1.txt', 'one\\n'), "
            "self.ws.write('g2.txt', 'two\\n'))"
        )
        assert r_gather.error is None, r_gather.error
        assert isinstance(r_gather.returned_value, list)
        assert len(r_gather.returned_value) == 2
        assert all(isinstance(item, FileWrite) for item in r_gather.returned_value)

        r_read = await executor.run_cell("await self.ws.read('app.py')")
        assert r_read.error is None, r_read.error
        assert isinstance(r_read.returned_value, WorkspaceMatch)
        assert "ALPHA" in r_read.returned_value.text

        r_search = await executor.run_cell("await self.ws.search('ALPHA', paths=['app.py'])")
        assert r_search.error is None, r_search.error
        assert isinstance(r_search.returned_value, SearchResult)
        assert len(r_search.returned_value) >= 1
        assert isinstance(r_search.returned_value[0], WorkspaceMatch)

        r_run = await executor.run_cell("await self.ws.run('echo sandbox-shell-ok')")
        assert r_run.error is None, r_run.error
        assert isinstance(r_run.returned_value, ShellResult)
        assert r_run.returned_value.returncode == 0
        assert "sandbox-shell-ok" in r_run.returned_value.stdout

        # 2. Full ws.read() -> anchor[1:2] -> await self.ws.replace(anchor, ...) cycle
        r_replace = await executor.run_cell(
            "anchor = await self.ws.read('app.py')\n"
            "sub = anchor[2:2]\n"
            "await self.ws.replace(sub, \"line2 = 'BETA'\\n\")"
        )
        assert r_replace.error is None, r_replace.error
        assert isinstance(r_replace.returned_value, FileWrite)
        assert "line2 = 'BETA'" in (tmp_path / "app.py").read_text()

        # 3. Passing WorkspaceText / ShellResult into ws.write(...) and self.v.*
        r_write_wt = await executor.run_cell(
            "txt = await self.ws.inspect(files=['g1.txt'])\n"
            "await self.ws.write('from_wt.txt', txt)"
        )
        assert r_write_wt.error is None, r_write_wt.error
        assert isinstance(r_write_wt.returned_value, FileWrite)
        assert type(r_write_wt.returned_value.new_text) is str
        assert "one" in (tmp_path / "from_wt.txt").read_text()

        r_write_sh = await executor.run_cell(
            "sh = await self.ws.run('echo from-shell')\n"
            "await self.ws.write('from_sh.txt', sh)"
        )
        assert r_write_sh.error is None, r_write_sh.error
        assert isinstance(r_write_sh.returned_value, FileWrite)
        assert type(r_write_sh.returned_value.new_text) is str
        assert "from-shell" in (tmp_path / "from_sh.txt").read_text()

        r_explicit_fw = await executor.run_cell(
            "return await self.ws.write('from_wt_explicit.txt', txt)"
        )
        assert r_explicit_fw.error is None, r_explicit_fw.error
        assert r_explicit_fw.explicit_return is True
        assert isinstance(r_explicit_fw.returned_value, FileWrite)
        assert type(r_explicit_fw.returned_value.new_text) is str

        r_roundtrip = await executor.run_cell(
            "self.v.last_txt = txt\n"
            "self.v.last_sh = sh\n"
            "(self.v.last_txt, self.v.last_sh)"
        )
        assert r_roundtrip.error is None, r_roundtrip.error
        assert isinstance(r_roundtrip.returned_value[0], WorkspaceText)
        assert isinstance(r_roundtrip.returned_value[1], ShellResult)

        # 4. Full self.todos.* lifecycle (including newly allowlisted methods)
        r_todo_add = await executor.run_cell("t1 = self.todos.add('first', step=1)\nt1")
        assert r_todo_add.error is None, r_todo_add.error
        assert isinstance(r_todo_add.returned_value, Todo)
        assert r_todo_add.returned_value.title == "first"

        r_todo_list = await executor.run_cell("self.todos.list_todos()")
        assert r_todo_list.error is None, r_todo_list.error
        assert isinstance(r_todo_list.returned_value, list)
        assert len(r_todo_list.returned_value) == 1
        assert isinstance(r_todo_list.returned_value[0], Todo)

        r_todo_cycle = await executor.run_cell(
            "act = self.todos.activate(t1)\n"
            "cur = self.todos.active()\n"
            "cmt = self.todos.comment(t1, 'checked')\n"
            "deact = self.todos.deactivate()\n"
            "done_t = self.todos.complete(t1)\n"
            "cleared = self.todos.clear_done()\n"
            "(act, cur, cmt, deact, done_t, cleared)"
        )
        assert r_todo_cycle.error is None, r_todo_cycle.error
        act, cur, cmt, deact, done_t, cleared = r_todo_cycle.returned_value
        assert isinstance(act, Todo) and act.id == r_todo_add.returned_value.id
        assert isinstance(cur, Todo) and cur.id == act.id
        assert isinstance(cmt, TodoComment) and cmt.body == "checked"
        assert isinstance(deact, Todo) and deact.id == act.id
        assert isinstance(done_t, Todo) and done_t.status == "done"
        assert cleared == 1
        assert agent.todos.list_todos() == []

        # 5. Implicit bare last-expression fallback preserves stdout & side effects
        for code, expected_fragment in (
            ("import re\nprint('re-ok')\nre.search('a', 'abc')", "Match"),
            ("class Foo:\n    pass\nprint('cls-ok')\nFoo()", "Foo"),
            (
                "import dataclasses\n@dataclasses.dataclass\nclass Node:\n    x: int\n"
                "print('dc-ok')\nNode(1)",
                "Node(x=1)",
            ),
            ("print('gen-ok')\n(i for i in range(3))", "generator"),
            ("print('cplx-ok')\ncomplex(1, 2)", "(1+2j)"),
        ):
            res = await executor.run_cell(code)
            assert res.error is None, (code, res.error)
            assert "-ok" in res.stdout
            assert expected_fragment in str(res.returned_value)

        # 6. _call survives spawn with unpicklable execution_locals; doc(_call.return_type) works
        r_call_doc = await executor.run_cell(
            "(doc(_call.return_type), str(_call.return_type), "
            "doc(*typing.get_args(_call.return_type)))"
        )
        assert r_call_doc.error is None, r_call_doc.error
        union_doc, union_str, member_docs = r_call_doc.returned_value
        assert isinstance(union_doc, str) and union_doc
        assert "Done" in union_str and "NeedInput" in union_str and "Waiting" in union_str
        assert "explanation" in member_docs

        # 7. Unawaited self.ws.write(...) must NOT eagerly mutate disk!
        r_unawaited = await executor.run_cell(
            "coro = self.ws.write('never_written.txt', 'nope')\n"
            "coro.close()\n"
            "'closed'"
        )
        assert r_unawaited.error is None, r_unawaited.error
        assert not (tmp_path / "never_written.txt").exists()

        # 8. Strict return_result paths (positional, keyword value=, and bad object rejection)
        r_ret_pos = await executor.run_cell("return_result(Done(explanation='ok-pos'))")
        assert r_ret_pos.error is None, r_ret_pos.error
        assert r_ret_pos.signal is not None
        assert r_ret_pos.signal.result == {"result": Done(explanation="ok-pos")}

        r_ret_kw = await executor.run_cell("return_result(value=Done(explanation='ok-kw'))")
        assert r_ret_kw.error is None, r_ret_kw.error
        assert r_ret_kw.signal is not None
        assert r_ret_kw.signal.result == {"result": Done(explanation="ok-kw")}

        r_ret_bad = await executor.run_cell("return_result(object())")
        assert isinstance(r_ret_bad.error, CellSerializationError)

        # 9. Direct and brokered show(Image(...)) still work
        r_img_direct = await executor.run_cell(f"show(Image({png_url!r}, 'image/png'))\n'shown'")
        assert r_img_direct.error is None, r_img_direct.error
        assert len(r_img_direct.images) == 1

        r_img_brokered = await executor.run_cell("self.media_probe.emit()")
        assert r_img_brokered.error is None, r_img_brokered.error
        assert r_img_brokered.returned_value == "brokered-ok"
        assert len(r_img_brokered.images) == 1

        # 10. ZoneInfo("UTC") and pure urllib.parse / http.HTTPStatus work inside sandbox
        r_stdlib = await executor.run_cell(
            "from zoneinfo import ZoneInfo\n"
            "import urllib.parse\n"
            "from http import HTTPStatus\n"
            "(str(ZoneInfo('UTC')), urllib.parse.urlparse('https://example.com/x').path, int(HTTPStatus.OK))"
        )
        assert r_stdlib.error is None, r_stdlib.error
        assert r_stdlib.returned_value == ("UTC", "/x", 200)
    finally:
        conn.close()
        await executor.aclose()
        await agent.close_tools()


@pytest.mark.asyncio
async def test_real_sandbox_worker_cancellation_cleans_up_and_recovers() -> None:
    executor = _make_real_executor(SimpleNamespace())
    try:
        warm = await executor.run_cell("x = 10\nx")
        assert warm.error is None
        assert warm.returned_value == 10

        task = asyncio.create_task(executor.run_cell("await asyncio.sleep(10)"))
        await asyncio.sleep(0.25)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # Worker was terminated cleanly; next cell runs on a fresh worker with no pipe corruption
        recovered = await executor.run_cell("1 + 1")
        assert recovered.error is None, recovered.error
        assert recovered.returned_value == 2
    finally:
        await executor.aclose()


def test_patched_worker_main_injects_fallback_return_result_for_linux_cold_start() -> None:
    """Linux cold-start worker.worker_main must inject fallback return_result without mutating caller init."""
    import multiprocessing as mp
    import threading

    from nooa.runtime.sandbox import worker
    from nooa.runtime.sandbox.config import ResolvedSpec

    nooa_compat.install_sandbox_boundary_compat()
    real_call = CurrentCall.from_method(
        CodingAgent.handle,
        kwargs={"notification": {"user_messages": ["test"]}},
    )
    codec = wire.Codec({wire.type_key(Done): Done})
    caller_builtins: dict[str, Any] = {
        "Done": Done,
        "NeedInput": NeedInput,
        "Waiting": Waiting,
        "_call": real_call,
    }
    init: dict[str, Any] = {
        "agent": SimpleNamespace(),
        "framework_builtins": caller_builtins,
        "restrictions": None,
        "spec": ResolvedSpec(
            filesystem=False,
            landlock_rules=(),
            block_network=False,
            env_allowlist=None,
            max_memory_mb=0,
            max_cpu_seconds=0,
        ),
        "max_error": None,
        "error_tail": None,
        "max_media": 100,
        "allowed_type_keys": frozenset(codec.types.keys()),
    }

    parent_conn, child_conn = mp.Pipe(duplex=True)
    prev_allowed = nooa_compat._worker_allowed_type_keys
    thread = threading.Thread(
        target=worker.worker_main,
        args=(child_conn, init),
        daemon=True,
    )
    thread.start()
    try:
        for req_id, code in (
            (1, "return_result(Done(explanation='cold-pos'))"),
            (2, "return_result(value=Done(explanation='cold-kw'))"),
            (3, "return_result(object())"),
        ):
            parent_conn.send({"op": "run", "id": req_id, "code": code, "execution_count": req_id})
            assert parent_conn.poll(5.0), f"timed out waiting for req {req_id}"
            msg = codec.loads(parent_conn.recv_bytes())
            assert msg["type"] == "response" and msg["id"] == req_id and msg["ok"] is True
            res = serialization.dto_to_result(
                serialization.dto_from_wire(msg["result"]),
                signal_factory=_ReturnResultSignal,
                codec=codec,
            )
            if req_id == 1:
                assert res.error is None, res.error
                assert res.signal is not None
                assert res.signal.result == {"result": Done(explanation="cold-pos")}
            elif req_id == 2:
                assert res.error is None, res.error
                assert res.signal is not None
                assert res.signal.result == {"result": Done(explanation="cold-kw")}
            else:
                assert isinstance(res.error, CellSerializationError)

        # Caller's init dict and framework_builtins remain unmodified (spawn-safe).
        assert "return_result" not in caller_builtins
        assert init["framework_builtins"] is caller_builtins

        parent_conn.send({"op": "shutdown"})
    finally:
        thread.join(timeout=5.0)
        parent_conn.close()
        child_conn.close()
        nooa_compat._worker_allowed_type_keys = prev_allowed
    assert not thread.is_alive()


def test_patched_worker_main_preserves_explicit_return_result() -> None:
    """When framework_builtins already provides return_result, worker.worker_main must keep it."""
    import multiprocessing as mp
    import threading

    from nooa.runtime.sandbox import worker
    from nooa.runtime.sandbox.config import ResolvedSpec

    nooa_compat.install_sandbox_boundary_compat()
    codec = wire.Codec({wire.type_key(Done): Done})

    def custom_return_result(label: str) -> None:
        raise _ReturnResultSignal(result={"custom": label})

    init: dict[str, Any] = {
        "agent": SimpleNamespace(),
        "framework_builtins": {"return_result": custom_return_result},
        "restrictions": None,
        "spec": ResolvedSpec(
            filesystem=False,
            landlock_rules=(),
            block_network=False,
            env_allowlist=None,
            max_memory_mb=0,
            max_cpu_seconds=0,
        ),
        "max_error": None,
        "error_tail": None,
        "max_media": 100,
        "allowed_type_keys": frozenset(codec.types.keys()),
    }

    parent_conn, child_conn = mp.Pipe(duplex=True)
    prev_allowed = nooa_compat._worker_allowed_type_keys
    thread = threading.Thread(
        target=worker.worker_main,
        args=(child_conn, init),
        daemon=True,
    )
    thread.start()
    try:
        parent_conn.send(
            {"op": "run", "id": 1, "code": "return_result('kept')", "execution_count": 1}
        )
        assert parent_conn.poll(5.0)
        msg = codec.loads(parent_conn.recv_bytes())
        assert msg["type"] == "response" and msg["ok"] is True
        res = serialization.dto_to_result(
            serialization.dto_from_wire(msg["result"]),
            signal_factory=_ReturnResultSignal,
            codec=codec,
        )
        assert res.error is None, res.error
        assert res.signal is not None
        assert res.signal.result == {"custom": "kept"}
        parent_conn.send({"op": "shutdown"})
    finally:
        thread.join(timeout=5.0)
        parent_conn.close()
        child_conn.close()
        nooa_compat._worker_allowed_type_keys = prev_allowed
    assert not thread.is_alive()


@pytest.mark.asyncio
async def test_web_browser_and_desktop_cross_the_real_broker(tmp_path, monkeypatch):
    from noah_code.approvals import ApprovalChoice

    monkeypatch.setenv("NOAH_CODE_COMPUTER", "1")
    config = NoahCodeConfig(session_dir=tmp_path / "sessions", auto_approve=True)
    agent = CodingAgent(Workspace(root=tmp_path.resolve()), config, llm=FakeLLMClient())
    approvals = []

    async def approve(request):
        approvals.append(request.decision.tool)
        return ApprovalChoice.ONCE

    async def call(action, arguments):
        if action == "browser_take_screenshot":
            return [SimpleNamespace(type="image", data="YWJj", mimeType="image/jpeg")]
        return "button [ref=e1]"

    async def connect():
        return SimpleNamespace(_call_tool=call)

    agent.approvals.set_handler(approve)
    agent.browse.bind(connect)
    monkeypatch.setattr(agent.computer._desktop, "run", lambda action: Image.from_bytes(
        b"abc", media_type="image/jpeg"
    ))
    agent.web._transport = SimpleNamespace(
        fetch=lambda url, **kw: ("text/html", '<a href="https://example.org/">Docs</a>')
    )
    executor = _make_real_executor(agent, restrictions=_codeact_config(config).restrictions)
    try:
        result = await executor.run_cell(
            "hits = await self.web.search('docs', limit=1)\n"
            "page = await self.browse.open('http://localhost:1234/')\n"
            "show(await self.browse.screenshot())\n"
            "show(await self.computer.screenshot())\n"
            "(hits, page, self.tools.list('computer'))"
        )
        assert result.error is None, result.error
        hits, page, tools = result.returned_value
        assert "Docs" in hits and "button" in page and "screenshot" in tools
        assert len(result.images) == 2
        assert approvals == ["computer.screenshot"]
        for private in ("self.browse.bind(None)", "self.computer._desktop.run('click')"):
            assert (await executor.run_cell(private)).error
    finally:
        await executor.aclose()
        await agent.close_tools()
