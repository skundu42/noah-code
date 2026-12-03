"""Subagent task tool."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from nooa.unifiedllm import FakeLLMClient, LLMResponse, ToolCall

from noah_code.approvals import ApprovalBroker, ApprovalChoice
from noah_code.config import DEFAULT_PERMISSION_RULES
from noah_code.permissions import PermissionEngine
from noah_code.tools.task_tools import TaskTools
from noah_code.workspace import Workspace


async def _always_once(_req):
    return ApprovalChoice.ONCE


@pytest.mark.asyncio
async def test_task_run_uses_named_agent_and_permission(tmp_path: Path) -> None:
    workspace = Workspace(root=tmp_path.resolve())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=True)
    seen: dict[str, str] = {}

    async def runner(spec, prompt: str) -> str:
        seen["name"] = spec.name
        seen["mode"] = spec.mode
        seen["prompt"] = prompt
        return f"{spec.name} found parser.py"

    tasks = TaskTools(
        workspace, engine, ApprovalBroker(engine, handler=_always_once), runner=runner
    )
    result = await tasks.run("explore", "Where is the parser?")

    assert seen["name"] == "explore"
    assert seen["mode"] == "plan"
    assert "Where is the parser?" in seen["prompt"]
    assert "parser.py" in result


@pytest.mark.asyncio
async def test_task_list_includes_builtins_and_project_agents(tmp_path: Path) -> None:
    agents_dir = tmp_path / ".noah-code" / "agents"
    agents_dir.mkdir(parents=True)
    (agents_dir / "review.md").write_text(
        "---\ndescription: review diffs\nmode: plan\n---\nReview the diff.\n"
    )
    workspace = Workspace(root=tmp_path.resolve())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=True)
    tasks = TaskTools(workspace, engine, ApprovalBroker(engine, handler=_always_once))

    listing = tasks.list()

    assert "explore" in listing
    assert "general" in listing
    assert "review" in listing
    assert "review diffs" in listing


@pytest.mark.asyncio
async def test_plan_mode_rejects_mutating_agents(tmp_path: Path) -> None:
    workspace = Workspace(root=tmp_path.resolve())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, mode="plan", auto_approve=True)
    tasks = TaskTools(workspace, engine, ApprovalBroker(engine, handler=_always_once))
    with pytest.raises(PermissionError, match="plan mode"):
        await tasks.run("general", "edit the parser")


@pytest.mark.asyncio
async def test_unknown_agent_is_rejected(tmp_path: Path) -> None:
    workspace = Workspace(root=tmp_path.resolve())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=True)
    tasks = TaskTools(workspace, engine, ApprovalBroker(engine, handler=_always_once))
    with pytest.raises(ValueError, match="unknown"):
        await tasks.run("does-not-exist", "go")


# ---------------------------------------------------------------------------
# Bounded results
# ---------------------------------------------------------------------------


class _DistillingChild:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.received: str | None = None

    async def distill_result(self, transcript: str) -> str:
        if self.fail:
            raise RuntimeError("summarizer down")
        self.received = transcript
        return "Findings: parser lives in src/parser.py"


@pytest.mark.asyncio
async def test_bound_result_passes_through_small_bodies() -> None:
    from noah_code.tools.task_tools import bound_result

    child = _DistillingChild()
    result = await bound_result(child, "explore", "short answer", max_chars=4000)
    assert result == "short answer"
    assert child.received is None


@pytest.mark.asyncio
async def test_bound_result_condenses_large_bodies_via_distill() -> None:
    from noah_code.tools.task_tools import bound_result

    child = _DistillingChild()
    body = "x" * 6000 + " END"
    result = await bound_result(child, "explore", body, max_chars=1000)
    assert "condensed from" in result
    assert "src/parser.py" in result
    # Only the bounded head of the transcript reaches the summarizer.
    assert child.received is not None and len(child.received) <= 24_000


@pytest.mark.asyncio
async def test_bound_result_falls_back_to_truncation_when_distill_fails() -> None:
    from noah_code.tools.task_tools import bound_result

    child = _DistillingChild(fail=True)
    body = "".join(f"line{i}\n" for i in range(2000))
    result = await bound_result(child, "general", body, max_chars=800)
    assert len(result) <= 800
    assert "chars omitted" in result
    assert "line0" in result and "line1999" in result


@pytest.mark.asyncio
async def test_bound_result_keeps_final_evidence_and_enforces_distilled_limit() -> None:
    from noah_code.tools.task_tools import bound_result

    class VerboseChild:
        async def distill_result(self, transcript: str) -> str:
            assert len(transcript) <= 24_000
            assert transcript.startswith("Initial request")
            assert transcript.endswith("FINAL: tests passed")
            return "Details " * 1000 + "FINAL: tests passed"

    body = "Initial request" + "x" * 30_000 + "FINAL: tests passed"
    result = await bound_result(VerboseChild(), "explore", body, max_chars=500)
    assert len(result) <= 500
    assert result.endswith("FINAL: tests passed")
    assert "condensed from" in result


# ---------------------------------------------------------------------------
# Concurrent fan-out
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_many_runs_concurrently_with_sections_and_isolation(
    tmp_path: Path,
) -> None:
    import asyncio

    workspace = Workspace(root=tmp_path.resolve())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=True)
    tasks = TaskTools(workspace, engine, ApprovalBroker(engine, handler=_always_once))

    active = 0
    peak = 0

    async def runner(spec, prompt: str) -> str:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.02)  # yield so assignments genuinely overlap
        active -= 1
        return f"{spec.name}:{prompt}"

    tasks._runner = runner  # noqa: SLF001
    combined = await tasks.run_many([("explore", "a"), ("general", "b")])

    assert "## explore\nexplore:a" in combined
    assert "## general\ngeneral:b" in combined
    assert peak == 2  # both ran concurrently


@pytest.mark.asyncio
async def test_run_many_respects_concurrency_limit(tmp_path: Path) -> None:
    import asyncio

    from noah_code.config import DEFAULT_PERMISSION_RULES as RULES

    workspace = Workspace(root=tmp_path.resolve())
    engine = PermissionEngine(RULES, auto_approve=True)
    tasks = TaskTools(workspace, engine, ApprovalBroker(engine, handler=_always_once))
    tasks._parent = SimpleNamespace(  # noqa: SLF001
        _config=SimpleNamespace(efficiency=SimpleNamespace(max_concurrent_subagents=1))
    )

    active = 0
    peak = 0

    async def runner(spec, prompt: str) -> str:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return "ok"

    tasks._runner = runner  # noqa: SLF001
    assignments = [("explore", f"q{i}") for i in range(4)]
    combined = await tasks.run_many(assignments)
    assert combined.count("ok") == 4
    assert peak == 1


@pytest.mark.asyncio
async def test_run_many_serializes_mutating_agents_but_keeps_readers_parallel(
    tmp_path: Path,
) -> None:
    import asyncio

    workspace = Workspace(root=tmp_path.resolve())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=True)
    tasks = TaskTools(workspace, engine, ApprovalBroker(engine, handler=_always_once))
    active_mutators = 0
    peak_mutators = 0
    active_total = 0
    peak_total = 0

    async def runner(spec, _prompt: str) -> str:
        nonlocal active_mutators, peak_mutators, active_total, peak_total
        active_total += 1
        peak_total = max(peak_total, active_total)
        if not spec.readonly:
            active_mutators += 1
            peak_mutators = max(peak_mutators, active_mutators)
        await asyncio.sleep(0.02)
        if not spec.readonly:
            active_mutators -= 1
        active_total -= 1
        return "ok"

    tasks._runner = runner  # noqa: SLF001
    await tasks.run_many(
        [("general", "edit a"), ("general", "edit b"), ("explore", "inspect")]
    )

    assert peak_mutators == 1
    assert peak_total >= 2


@pytest.mark.asyncio
async def test_run_many_captures_per_item_errors(tmp_path: Path) -> None:
    workspace = Workspace(root=tmp_path.resolve())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=True)
    tasks = TaskTools(workspace, engine, ApprovalBroker(engine, handler=_always_once))

    async def runner(spec, prompt: str) -> str:
        if spec.name == "general":
            raise ValueError("boom")
        return "fine"

    tasks._runner = runner  # noqa: SLF001
    combined = await tasks.run_many([("explore", "a"), ("general", "b")])
    assert "fine" in combined
    assert "error: ValueError: boom" in combined


@pytest.mark.asyncio
async def test_run_many_validates_before_spawning(tmp_path: Path) -> None:
    workspace = Workspace(root=tmp_path.resolve())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=True)

    called: list[str] = []

    async def runner(spec, prompt: str) -> str:
        called.append(spec.name)
        return "ran"

    tasks = TaskTools(
        workspace, engine, ApprovalBroker(engine, handler=_always_once), runner=runner
    )
    with pytest.raises(ValueError, match="unknown agent"):
        await tasks.run_many([("explore", "a"), ("nope", "b")])
    assert called == []
    with pytest.raises(ValueError, match="at least one"):
        await tasks.run_many([])


@pytest.mark.asyncio
async def test_run_many_child_cancellation_drains_writer_and_releases_mutation_lane(
    tmp_path: Path,
) -> None:
    import asyncio

    started = []
    settled = []
    both_started = asyncio.Event()

    async def runner(spec, prompt):
        if prompt == "recover":
            return "recovered"
        started.append(spec.name)
        if len(started) == 2:
            both_started.set()
        try:
            await both_started.wait()
            if spec.name == "explore":
                raise asyncio.CancelledError
            await asyncio.Event().wait()
        finally:
            settled.append(spec.name)

    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=True)
    tasks = TaskTools(
        Workspace(root=tmp_path), engine, ApprovalBroker(engine), runner=runner,
    )
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(
            tasks.run_many([("explore", "read"), ("general", "edit")]), timeout=2,
        )
    assert set(settled) == {"explore", "general"}
    assert {row["state"] for row in tasks.snapshot()} == {"cancelled"}
    assert await asyncio.wait_for(tasks.run("general", "recover"), timeout=2) == "recovered"


@pytest.mark.asyncio
async def test_task_lifecycle_snapshot_exposes_live_and_completed_work(tmp_path: Path) -> None:
    import asyncio

    workspace = Workspace(root=tmp_path.resolve())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=True)
    started = asyncio.Event()
    release = asyncio.Event()
    events: list[dict] = []

    async def runner(_spec, _prompt: str) -> str:
        started.set()
        await release.wait()
        return "found parser.py"

    tasks = TaskTools(
        workspace,
        engine,
        ApprovalBroker(engine, handler=_always_once),
        runner=runner,
    )
    tasks.set_lifecycle_handler(lambda activity: events.append(activity))
    pending = asyncio.create_task(tasks.run("explore", "find the parser"))
    await started.wait()

    live = tasks.snapshot()
    assert len(live) == 1
    assert live[0]["agent"] == "explore"
    assert live[0]["state"] == "running"
    assert live[0]["readonly"] is True

    release.set()
    assert await pending == "found parser.py"
    completed = tasks.snapshot()
    assert completed[-1]["state"] == "completed"
    assert completed[-1]["result_preview"] == "found parser.py"
    assert [event["state"] for event in events] == ["queued", "running", "completed"]


@pytest.mark.asyncio
async def test_collaborate_fans_out_then_hands_reports_to_lead(tmp_path: Path) -> None:
    workspace = Workspace(root=tmp_path.resolve())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=True)
    calls: list[tuple[str, str]] = []

    async def runner(spec, prompt: str) -> str:
        calls.append((spec.name, prompt))
        if spec.name == "general":
            assert "Teammate reports" in prompt
            assert "parser report" in prompt
            assert "tests report" in prompt
            return "ship the parser fix"
        return "parser report" if "parser" in prompt else "tests report"

    tasks = TaskTools(
        workspace,
        engine,
        ApprovalBroker(engine, handler=_always_once),
        runner=runner,
    )

    result = await tasks.collaborate(
        "Fix the parser safely",
        [("explore", "inspect parser"), ("explore", "inspect tests")],
    )

    assert [name for name, _prompt in calls].count("explore") == 2
    assert calls[-1][0] == "general"
    assert "Team lead · general" in result
    assert "ship the parser fix" in result


# ---------------------------------------------------------------------------
# Engine isolation
# ---------------------------------------------------------------------------


def test_child_engine_clones_rules_and_sets_mode_without_touching_parent() -> None:
    from noah_code.config import PermissionRule
    from noah_code.permissions import PermissionCategory
    from noah_code.tools.task_tools import _child_engine

    rules = list(DEFAULT_PERMISSION_RULES)
    parent = PermissionEngine(rules, mode="build", auto_approve=True)
    parent.add_session_rule(PermissionRule(category="bash", pattern="pytest*", action="allow"))

    clone = _child_engine(parent, "plan")

    assert clone.mode == "plan"
    assert parent.mode == "build"
    # session rules carried over
    assert len(clone.snapshot_session_rules()) == 1

    read_decision = clone.decide(PermissionCategory.BASH.value, "rg parser src/")
    assert read_decision.action == "allow"
    # plan mode still denies mutating commands inside the child
    mutating = clone.decide(PermissionCategory.BASH.value, "pytest -q tests/x.py")
    assert mutating.action == "deny"
    # while the build-mode parent allows the same command through its session rule
    parent_decision = parent.decide(PermissionCategory.BASH.value, "pytest -q tests/x.py")
    assert parent_decision.action == "allow"

    # mutating the clone must not leak into the parent
    clone.add_session_rule(PermissionRule(category="bash", pattern="ls*", action="allow"))
    assert len(parent.snapshot_session_rules()) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "job_state", ["running", "completed", "missing", "needs_input", "condensed_input"]
)
async def test_subagent_handles_wait_and_input_outcomes(
    tmp_path: Path, job_state: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import json

    from noah_code.agent import CodingAgent
    from noah_code.agents import builtin_agents
    from noah_code.config import NoahCodeConfig
    from noah_code.tools.task_tools import run_subagent

    codes = [
        (
            'await self.processes.start("sleep 0.05", name="verify")\n'
            if job_state in {"running", "completed"} else ''
        )
        + ('await asyncio.sleep(0.15)\n' if job_state == "completed" else '')
        + 'return_result(Waiting(explanation="awaiting verification", on=["verify"]))',
        'self.message(await self.processes.status())\n'
        'return_result(Done(explanation="verified completion"))',
    ]
    if job_state in {"needs_input", "condensed_input"}:
        codes[0] = 'return_result(NeedInput(question="choose a target"))'
    if job_state == "condensed_input":
        async def condense_without_control_markers(*_args, **_kwargs):
            return "choose a target"

        monkeypatch.setattr(
            "noah_code.tools.task_tools.bound_result", condense_without_control_markers
        )
    llm = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                raw_response=None,
                content="",
                tool_calls=[ToolCall(id=str(index), name="execute_python", arguments=json.dumps({"code": code}))],
                finish_reason="tool_calls",
            )
            for index, code in enumerate(codes)
        ]
    )
    parent = CodingAgent(
        Workspace(root=tmp_path.resolve()),
        NoahCodeConfig(auto_approve=True, unsafe_inprocess_code_execution=True),
        llm=llm,
        nested=True,
    )
    general = next(spec for spec in builtin_agents() if spec.name == "general")
    tasks = TaskTools(parent.ws._workspace, parent.engine, parent.approvals, parent=parent)
    try:
        if job_state == "missing":
            with pytest.raises(RuntimeError, match="WAIT without a running"):
                await asyncio.wait_for(run_subagent(parent, general, "verify"), timeout=5)
            assert llm.call_count == 1
            return
        result = await asyncio.wait_for(
            tasks.run("general", "verify")
            if job_state in {"needs_input", "condensed_input"}
            else run_subagent(parent, general, "verify"),
            timeout=5,
        )
    finally:
        await parent.close_tools()

    if job_state in {"needs_input", "condensed_input"}:
        assert "[NEED_INPUT] choose a target" in result
        assert tasks.snapshot()[-1]["state"] == "needs_input"
        assert llm.call_count == 1
        return
    assert llm.call_count == 2
    assert "verified completion" in result
    assert "[completed]" in result and "exit=0" in result


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["completed", "needs_input", "failed", "cancelled", "prose"])
async def test_task_lifecycle_uses_typed_outcome(tmp_path: Path, outcome: str) -> None:
    import asyncio

    from noah_code.tools.task_tools import TaskResult

    async def runner(_spec, _prompt):
        if outcome == "failed":
            raise RuntimeError("check failed")
        if outcome == "cancelled":
            raise asyncio.CancelledError
        if outcome == "prose":
            return "[NEED_INPUT] is just quoted report text"
        return TaskResult("report", "needs_input" if outcome == "needs_input" else "completed")

    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=True)
    tasks = TaskTools(
        Workspace(root=tmp_path), engine,
        ApprovalBroker(engine, handler=_always_once), runner=runner,
    )
    if outcome in {"failed", "cancelled"}:
        with pytest.raises(RuntimeError if outcome == "failed" else asyncio.CancelledError):
            await tasks.run("explore", "inspect")
    else:
        assert isinstance(await tasks.run("explore", "inspect"), str)
    assert tasks.snapshot()[-1]["state"] == ("completed" if outcome == "prose" else outcome)


@pytest.mark.asyncio
async def test_subagent_agent_message_subscription_need_input_explanation_and_unsub(
    tmp_path: Path,
) -> None:
    import asyncio
    import json

    from noah_code.agent import CodingAgent
    from noah_code.agents import builtin_agents
    from noah_code.config import NoahCodeConfig
    from noah_code.tools.task_tools import run_subagent

    # 1) Multiple self.message() calls arrive via AgentMessage event subscription (no _render_message).
    llm_done = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                raw_response=None,
                content="",
                tool_calls=[
                    ToolCall(
                        id="0",
                        name="execute_python",
                        arguments=json.dumps(
                            {
                                "code": (
                                    'self.message("progress note alpha")\n'
                                    'self.message("progress note beta")\n'
                                    'return_result(Done(explanation="finished cleanly"))'
                                )
                            }
                        ),
                    )
                ],
                finish_reason="tool_calls",
            )
        ]
    )
    parent = CodingAgent(
        Workspace(root=tmp_path.resolve()),
        NoahCodeConfig(auto_approve=True, unsafe_inprocess_code_execution=True),
        llm=llm_done,
        nested=True,
    )
    explore = next(spec for spec in builtin_agents() if spec.name == "explore")
    try:
        out = await asyncio.wait_for(run_subagent(parent, explore, "check notes"), timeout=5)
    finally:
        await parent.close_tools()
    assert "progress note alpha" in out
    assert "progress note beta" in out
    assert "finished cleanly" in out

    # 2) NeedInput.explanation is preserved as fallback status text when reason is omitted.
    llm_need = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                raw_response=None,
                content="",
                tool_calls=[
                    ToolCall(
                        id="0",
                        name="execute_python",
                        arguments=json.dumps(
                            {
                                "code": (
                                    'return_result(NeedInput('
                                    'question="Deploy to staging or prod?", '
                                    'explanation="blocked on environment choice"))'
                                )
                            }
                        ),
                    )
                ],
                finish_reason="tool_calls",
            )
        ]
    )
    parent2 = CodingAgent(
        Workspace(root=tmp_path.resolve()),
        NoahCodeConfig(auto_approve=True, unsafe_inprocess_code_execution=True),
        llm=llm_need,
        nested=True,
    )
    tasks = TaskTools(parent2.ws._workspace, parent2.engine, parent2.approvals, parent=parent2)
    try:
        need_out = await asyncio.wait_for(tasks.run("explore", "deploy"), timeout=5)
    finally:
        await parent2.close_tools()
    assert need_out.startswith("[NEED_INPUT] ")
    assert "Deploy to staging or prod?" in need_out
    assert "blocked on environment choice" in need_out
    assert tasks.snapshot()[-1]["state"] == "needs_input"

    # 3) Duck-typed NeedInput with only explanation falls back cleanly & AgentMessage unsub runs on teardown.
    from nooa.interactive import NeedInput as _NeedInput

    unsub_called = False
    created_children: list[object] = []
    real_coding_agent = CodingAgent

    class _TrackingCodingAgent(real_coding_agent):  # type: ignore[misc]
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created_children.append(self)
            real_on = self.event_manager.on

            def _wrapped_on(event_type, callback):
                real_unsub = real_on(event_type, callback)
                if event_type == "AgentMessage":
                    def _tracked_unsub():
                        nonlocal unsub_called
                        unsub_called = True
                        real_unsub()

                    return _tracked_unsub
                return real_unsub

            self.event_manager.on = _wrapped_on  # type: ignore[method-assign]

        async def handle(self, _notification):  # type: ignore[override]
            fake = _NeedInput.model_construct(question="", reason=None, explanation="need confirmation details")
            return fake

    import noah_code.agent as _agent_mod

    orig_cls = _agent_mod.CodingAgent
    _agent_mod.CodingAgent = _TrackingCodingAgent  # type: ignore[misc]
    parent3 = real_coding_agent(
        Workspace(root=tmp_path.resolve()),
        NoahCodeConfig(auto_approve=True, unsafe_inprocess_code_execution=True),
        llm=FakeLLMClient(),
        nested=True,
    )
    try:
        fallback_out = await asyncio.wait_for(run_subagent(parent3, explore, "confirm"), timeout=5)
    finally:
        _agent_mod.CodingAgent = orig_cls  # type: ignore[misc]
        await parent3.close_tools()
    assert fallback_out == "[NEED_INPUT] need confirmation details"
    assert unsub_called is True
    assert created_children and not hasattr(created_children[0], "_render_message")


@pytest.mark.asyncio
async def test_subagent_distributed_tracing_nests_under_parent_cell_and_isolates_context(
    tmp_path: Path,
) -> None:
    import asyncio
    import json

    from nooa.runtime.hooks import get_hooks, set_hooks
    from nooa.tracing import get_span_attributes, session_scope
    from nooa.tracing._hooks_impl import OpenInferenceHooks, _current_code_execution
    from nooa.tracing._session_processor import SessionSpanProcessor
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from noah_code.agent import CodingAgent
    from noah_code.agents import builtin_agents
    from noah_code.config import NoahCodeConfig
    from noah_code.tools.task_tools import run_subagent

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SessionSpanProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test.subagent.tracing")
    hooks = OpenInferenceHooks(tracer=tracer)

    llm = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                raw_response=None,
                content="",
                tool_calls=[
                    ToolCall(
                        id="0",
                        name="execute_python",
                        arguments=json.dumps(
                            {"code": 'return_result(Done(explanation="traced ok"))'}
                        ),
                    )
                ],
                finish_reason="tool_calls",
            )
        ]
    )
    parent = CodingAgent(
        Workspace(root=tmp_path.resolve()),
        NoahCodeConfig(auto_approve=True, unsafe_inprocess_code_execution=True),
        llm=llm,
        nested=True,
    )
    explore = next(spec for spec in builtin_agents() if spec.name == "explore")
    prev_hooks = get_hooks()
    set_hooks(hooks)
    try:
        with session_scope("sess-parent-trace"):
            parent_cell_span = tracer.start_span("code_execution")
            token = _current_code_execution.set((parent_cell_span, None))
            try:
                out = await asyncio.wait_for(
                    run_subagent(parent, explore, "trace me"), timeout=5
                )
            finally:
                _current_code_execution.reset(token)
                parent_cell_span.end()
            # Subagent span attributes must NOT leak into the parent context!
            assert "noah.subagent.name" not in get_span_attributes()
    finally:
        set_hooks(prev_hooks)
        await parent.close_tools()
        provider.shutdown()

    assert "traced ok" in out
    spans = exporter.get_finished_spans()
    child_handle_spans = [
        span
        for span in spans
        if span.name == "method.handle"
        and (span.attributes or {}).get("agent.name") == "subagent:explore"
    ]
    assert child_handle_spans, f"expected subagent:explore method.handle span in {[s.name for s in spans]}"
    child_span = child_handle_spans[0]
    parent_ctx = parent_cell_span.get_span_context()
    assert child_span.context.trace_id == parent_ctx.trace_id
    assert child_span.parent is not None
    assert child_span.parent.span_id == parent_ctx.span_id
    attrs = dict(child_span.attributes or {})
    assert attrs["agent.name"] == "subagent:explore"
    assert attrs["session.id"] == "sess-parent-trace"
    assert attrs["noah.subagent.name"] == "explore"
    assert attrs["noah.subagent.mode"] == "plan"
    assert attrs["noah.subagent.readonly"] is True
