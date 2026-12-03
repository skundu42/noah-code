"""Structured mid-turn questions."""

from __future__ import annotations

import asyncio

import pytest

from noah_code.approvals import ApprovalBroker, ApprovalChoice
from noah_code.config import DEFAULT_PERMISSION_RULES
from noah_code.permissions import PermissionEngine
from noah_code.tools.question_tools import QuestionAnswer, QuestionPrompt, QuestionTools


async def _always_once(_req):
    return ApprovalChoice.ONCE


@pytest.mark.asyncio
async def test_question_returns_selected_options() -> None:
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=True)
    approvals = ApprovalBroker(engine, handler=_always_once)

    async def answer(prompts: list[QuestionPrompt]) -> QuestionAnswer:
        assert prompts[0].header == "Approach"
        assert prompts[0].options[1] == "worktrees"
        return QuestionAnswer(selections=["worktrees"], custom="")

    ask = QuestionTools(engine, approvals, handler=answer)
    result = await ask.question(
        "Approach",
        "How should isolated work land?",
        ["branches", "worktrees"],
    )
    assert "worktrees" in result
    assert "Approach" in result


@pytest.mark.asyncio
async def test_question_is_allowed_in_plan_mode() -> None:
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, mode="plan", auto_approve=True)

    async def answer(_prompts: list[QuestionPrompt]) -> QuestionAnswer:
        return QuestionAnswer(selections=["keep plan mode"], custom="")

    ask = QuestionTools(engine, ApprovalBroker(engine, handler=_always_once), handler=answer)
    result = await ask.question("Mode", "Stay in plan?", ["keep plan mode", "switch to build"])
    assert "keep plan mode" in result


@pytest.mark.asyncio
async def test_question_allows_free_text_only_and_validates_inputs() -> None:
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=True)

    async def free_text(prompts: list[QuestionPrompt]) -> QuestionAnswer:
        assert len(prompts) == 1
        assert prompts[0].options == ()
        return QuestionAnswer(selections=[], custom="use sqlite")

    ask = QuestionTools(engine, ApprovalBroker(engine, handler=_always_once), handler=free_text)
    result = await ask.question("Database", "Which engine should we use?", [])
    assert "Database" in result
    assert "use sqlite" in result

    with pytest.raises(ValueError, match="strings"):
        await ask.question("Bad", "Pick one", [123])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="prompt or header"):
        await ask.question("   ", "   ", [])


@pytest.mark.asyncio
async def test_questions_batch_supports_multiple_prompts_and_console_handler() -> None:
    from noah_code.tools.question_tools import console_question_handler

    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=True)
    received_prompts: list[QuestionPrompt] = []

    async def batch_handler(prompts: list[QuestionPrompt]) -> QuestionAnswer:
        received_prompts.extend(prompts)
        return QuestionAnswer(
            selections=["sqlite"],
            custom="noah_db",
            answers=[
                QuestionAnswer(selections=["sqlite"], custom=""),
                QuestionAnswer(selections=[], custom="noah_db"),
            ],
        )

    ask = QuestionTools(engine, ApprovalBroker(engine, handler=_always_once), handler=batch_handler)
    result = await ask.questions(
        [
            {"header": "Storage", "prompt": "Choose backend", "options": ["sqlite", "postgres"]},
            {"header": "Name", "prompt": "Database name?", "options": []},
        ]
    )
    assert len(received_prompts) == 2
    assert "Q1: Storage" in result and "A1: sqlite" in result
    assert "Q2: Name" in result and "A2: noah_db" in result

    with pytest.raises(ValueError, match="non-empty"):
        await ask.questions([])

    # Exercise console_question_handler with mixed options + free-text prompts.
    replies = iter(["2", "custom-db-name"])
    emitted: list[str] = []

    async def fake_reader(_label: str) -> str:
        return next(replies)

    console_ans = await console_question_handler(
        received_prompts, printer=emitted.append, reader=fake_reader
    )
    assert console_ans.selections == ["postgres"]
    assert console_ans.custom == "custom-db-name"
    assert console_ans.answers is not None and len(console_ans.answers) == 2
    assert console_ans.answers[0].selections == ["postgres"]
    assert console_ans.answers[1].custom == "custom-db-name"


class _RecordingRuntime:
    def __init__(self) -> None:
        self.resolutions: list[tuple[str, object, dict]] = []

    def begin_interaction(self, _kind: str, payload: dict) -> str:
        return f"i-{len(self.resolutions)}"

    def resolve_interaction(self, interaction_id: str, outcome: object, **kwargs: object) -> None:
        self.resolutions.append((interaction_id, outcome, kwargs))


@pytest.mark.asyncio
async def test_question_timeout_cancels_pending_handler() -> None:
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=True)
    runtime = _RecordingRuntime()
    cancelled = asyncio.Event()

    async def slow(prompts: list[QuestionPrompt]) -> QuestionAnswer:
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        raise AssertionError("handler should not complete")

    ask = QuestionTools(
        engine,
        ApprovalBroker(engine),
        handler=slow,
        runtime=runtime,
        timeout_seconds=0.01,
    )
    with pytest.raises(TimeoutError, match="timed out"):
        await ask.question("Slow", "Waiting", ["a"])
    assert cancelled.is_set()
    assert runtime.resolutions[0][2] == {"state": "timed_out"}


@pytest.mark.asyncio
async def test_timeout_does_not_discard_completed_result() -> None:
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=True)

    async def quick(prompts: list[QuestionPrompt]) -> QuestionAnswer:
        return QuestionAnswer(selections=["done"])

    ask = QuestionTools(
        engine,
        ApprovalBroker(engine),
        handler=quick,
        timeout_seconds=0.01,
    )
    result = await ask.question("Quick", "Answered at the boundary", ["done"])
    assert "done" in result
