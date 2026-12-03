"""Ask the user structured questions mid-turn."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from nooa import Skill

from noah_code.approvals import ApprovalBroker
from noah_code.permissions import PermissionCategory, PermissionEngine

_MAX_BATCH_QUESTIONS = 10


@dataclass(frozen=True)
class QuestionPrompt:
    header: str
    prompt: str
    options: tuple[str, ...] = ()
    multi_select: bool = False


@dataclass(frozen=True)
class QuestionAnswer:
    selections: list[str]
    custom: str = ""
    answers: list[QuestionAnswer] | None = None


QuestionHandler = Callable[[list[QuestionPrompt]], Awaitable[QuestionAnswer]]


def _coerce_prompt(raw: QuestionPrompt | dict[str, Any], index: int) -> QuestionPrompt:
    if isinstance(raw, QuestionPrompt):
        if not raw.header.strip() and not raw.prompt.strip():
            raise ValueError(f"question {index} requires a prompt or header")
        return QuestionPrompt(
            header=raw.header.strip() or f"Question {index}",
            prompt=raw.prompt.strip(),
            options=tuple(opt.strip() for opt in raw.options if opt.strip()),
            multi_select=bool(raw.multi_select),
        )
    if not isinstance(raw, dict):
        raise ValueError(f"question {index} must be a dict or QuestionPrompt")
    header_raw = raw.get("header", "")
    prompt_raw = raw.get("prompt", raw.get("question", ""))
    if not isinstance(header_raw, str) or not isinstance(prompt_raw, str):
        raise ValueError(f"question {index} header and prompt must be strings")
    header = header_raw.strip()
    prompt = prompt_raw.strip()
    if not header and not prompt:
        raise ValueError(f"question {index} requires a prompt or header")
    options_raw = raw.get("options", ())
    if options_raw is None:
        options_raw = ()
    if not isinstance(options_raw, (list, tuple)) or any(
        not isinstance(item, str) for item in options_raw
    ):
        raise ValueError("question options must be strings")
    cleaned_options = tuple(item.strip() for item in options_raw if item.strip())
    return QuestionPrompt(
        header=header or f"Question {index}",
        prompt=prompt,
        options=cleaned_options,
        multi_select=bool(raw.get("multi_select", False)),
    )


def _format_answer_text(answer: QuestionAnswer) -> str:
    chosen = answer.selections or []
    custom = answer.custom.strip()
    return "; ".join([*chosen, *([custom] if custom else [])])


class QuestionTools(Skill):
    """Pause the turn and collect structured or free-text answers from the user."""

    def __init__(
        self,
        engine: PermissionEngine,
        approvals: ApprovalBroker,
        *,
        handler: QuestionHandler | None = None,
        runtime: Any = None,
        timeout_seconds: float = 86_400.0,
    ) -> None:
        super().__init__()
        self._engine = engine
        self._approvals = approvals
        self._handler = handler
        self._runtime = runtime
        self._timeout_seconds = timeout_seconds
        self._ui_lock = asyncio.Lock()

    def set_handler(self, handler: QuestionHandler | None) -> None:
        self._handler = handler

    async def question(
        self,
        header: str,
        prompt: str,
        options: list[str] | None = None,
        multi_select: bool = False,
    ) -> str:
        """Ask one structured or free-text question and return the user's answer.

        Pass ``options=[]`` (or omit ``options``) for a free-text-only prompt.
        """
        if options is not None and (
            not isinstance(options, (list, tuple))
            or any(not isinstance(item, str) for item in options)
        ):
            raise ValueError("question options must be strings")
        if not header.strip() and not prompt.strip():
            raise ValueError("question requires a prompt or header")
        cleaned = [item.strip() for item in (options or ()) if item.strip()]
        item = QuestionPrompt(
            header=header.strip() or "Question",
            prompt=prompt.strip(),
            options=tuple(cleaned),
            multi_select=bool(multi_select),
        )
        return await self._ask_prompts([item], tool="question")

    async def questions(
        self,
        items: list[dict[str, Any] | QuestionPrompt],
    ) -> str:
        """Ask a batch of structured and/or free-text questions in one interaction."""
        if not isinstance(items, (list, tuple)) or not items:
            raise ValueError("questions requires a non-empty list of question items")
        if len(items) > _MAX_BATCH_QUESTIONS:
            raise ValueError(f"questions accepts at most {_MAX_BATCH_QUESTIONS} items")
        prompts = [_coerce_prompt(raw, idx) for idx, raw in enumerate(items, start=1)]
        return await self._ask_prompts(prompts, tool="questions")

    async def _ask_prompts(self, prompts: list[QuestionPrompt], *, tool: str) -> str:
        target = ", ".join(item.header or item.prompt for item in prompts)
        await self._approvals.require(
            self._engine.decide(
                PermissionCategory.QUESTION,
                target,
                tool=tool,
            )
        )
        if self._handler is None:
            raise PermissionError("question tool has no UI handler")
        runtime = self._runtime
        interaction_id = ""
        if runtime is not None:
            if len(prompts) == 1:
                first = prompts[0]
                payload: dict[str, Any] = {
                    "header": first.header,
                    "prompt": first.prompt,
                    "options": list(first.options),
                    "multi_select": first.multi_select,
                }
            else:
                payload = {
                    "questions": [
                        {
                            "header": item.header,
                            "prompt": item.prompt,
                            "options": list(item.options),
                            "multi_select": item.multi_select,
                        }
                        for item in prompts
                    ]
                }
            interaction_id = runtime.begin_interaction("question", payload)
        try:
            async with self._ui_lock:
                answer = await self._await_handler(prompts)
        except asyncio.CancelledError:
            if interaction_id:
                assert runtime is not None
                runtime.resolve_interaction(interaction_id, "cancelled", state="cancelled")
            raise
        except TimeoutError as exc:
            if interaction_id:
                assert runtime is not None
                runtime.resolve_interaction(interaction_id, "timeout", state="timed_out")
            raise TimeoutError("user question timed out") from exc
        except Exception as exc:
            if interaction_id:
                assert runtime is not None
                runtime.resolve_interaction(interaction_id, str(exc), state="error")
            raise

        chosen = answer.selections or []
        custom = answer.custom.strip()
        if interaction_id:
            assert runtime is not None
            outcome: dict[str, Any] = {"selections": chosen, "custom": custom}
            if answer.answers is not None:
                outcome["answers"] = [
                    {"selections": sub.selections, "custom": sub.custom.strip()}
                    for sub in answer.answers
                ]
            runtime.resolve_interaction(interaction_id, outcome)

        if len(prompts) == 1:
            item = prompts[0]
            parts = [
                f"Q: {item.header}",
                item.prompt,
                "A: " + _format_answer_text(answer),
            ]
            return "\n".join(part for part in parts if part).strip()

        if answer.answers is not None and len(answer.answers) == len(prompts):
            blocks: list[str] = []
            for idx, (item, sub_ans) in enumerate(zip(prompts, answer.answers, strict=True), start=1):
                parts = [
                    f"Q{idx}: {item.header}",
                    item.prompt,
                    f"A{idx}: " + _format_answer_text(sub_ans),
                ]
                blocks.append("\n".join(part for part in parts if part).strip())
            return "\n\n".join(blocks)

        blocks = []
        for idx, item in enumerate(prompts, start=1):
            parts = [f"Q{idx}: {item.header}", item.prompt]
            blocks.append("\n".join(part for part in parts if part).strip())
        combined = _format_answer_text(answer)
        blocks.append(f"A: {combined}")
        return "\n\n".join(blocks)

    async def _await_handler(self, prompts: list[QuestionPrompt]) -> QuestionAnswer:
        """Await the handler, never discarding a result that arrived at timeout."""

        assert self._handler is not None
        task = asyncio.ensure_future(self._handler(prompts))
        try:
            await asyncio.wait({task}, timeout=self._timeout_seconds)
            if not task.done():
                raise TimeoutError("user question timed out")
            return task.result()
        except BaseException:
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
            raise


async def console_question_handler(
    prompts: list[QuestionPrompt],
    *,
    printer: Callable[[str], None] | None = None,
    reader: Callable[[str], Awaitable[str]] | None = None,
) -> QuestionAnswer:
    """Numbered-option and free-text fallback for the line-oriented console."""

    emit = printer or print

    async def _read(label: str) -> str:
        if reader is not None:
            return await reader(label)
        return await asyncio.to_thread(input, label)

    selections: list[str] = []
    custom_bits: list[str] = []
    per_question: list[QuestionAnswer] = []
    for item in prompts:
        emit(f"{item.header}: {item.prompt}")
        if not item.options:
            raw = (await _read("answer> ")).strip()
            if raw:
                custom_bits.append(raw)
            per_question.append(QuestionAnswer(selections=[], custom=raw))
            continue

        for index, option in enumerate(item.options, start=1):
            emit(f"  [{index}] {option}")
        emit("  [0] other")
        raw = (await _read("answer> ")).strip()
        q_selections: list[str] = []
        q_custom = ""
        if raw in {"0", "other", "o"}:
            q_custom = (await _read("custom> ")).strip()
            if q_custom:
                custom_bits.append(q_custom)
        elif raw.isdigit() and 1 <= int(raw) <= len(item.options):
            picked = item.options[int(raw) - 1]
            q_selections.append(picked)
            selections.append(picked)
        elif "," in raw:
            parts = [part.strip() for part in raw.split(",") if part.strip()]
            if parts and all(part.isdigit() and 1 <= int(part) <= len(item.options) for part in parts):
                for part in dict.fromkeys(parts):
                    picked = item.options[int(part) - 1]
                    q_selections.append(picked)
                    selections.append(picked)
            elif raw:
                q_custom = raw
                custom_bits.append(raw)
        elif raw:
            q_custom = raw
            custom_bits.append(raw)
        per_question.append(QuestionAnswer(selections=q_selections, custom=q_custom))
    return QuestionAnswer(
        selections=selections,
        custom=" ".join(part for part in custom_bits if part),
        answers=per_question,
    )
