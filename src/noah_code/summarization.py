"""Coding-specific conversation compaction and cached Markdown block formatting.

Compaction runs two passes over the evicted range:

1. Pointer eviction (free): complete event fields containing spilled outputs
   (and oversized unspilled Python outputs during compaction) are saved before
   replacement by ``self.ws.read_output`` stubs. A field may contain several
   results, so its first spill is not a complete backup.
2. Narrative summarization (LLM): whatever remains is compressed into the
   structured coding checkpoint.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
from dataclasses import dataclass
from typing import Any

from nooa import hidden, no_trace, strategy
from nooa.agents.summarization import TokenBudgetSummarizer, _in_summary_fork, context_budget
from nooa.config import PredictConfig
from nooa.context_blocks import ResultStatus, ToolCallEvent
from nooa.context_blocks.formatter import (
    FORMAT_MARKDOWN,
    BlockFormatter,
    FormatType,
    _event_blocks_to_messages,
    _markdown_message_content,
    _markdown_system_block,
)
from nooa.context_blocks.models import (
    BlockPart,
    MessagePart,
    RenderedMessage,
    ResolvedBlock,
    Role,
    TextPart,
)
from nooa.llm_types import CacheBoundary

from noah_code.predict import ISOLATED_PREDICT_CONTEXT, LeanPredictStrategy
from noah_code.redaction import redact_secrets
from noah_code.tool_output import ToolOutputStore

logger = logging.getLogger(__name__)

_SPILL_NOTICE = re.compile(r"full output id=[0-9a-f]{20}; read with (?:await )?self\.ws\.read_output\(")

#: Bodies below this size stay for narrative summarization; eviction targets
#: only genuinely large spilled outputs.
EVICT_FLOOR_CHARS = 2000

#: Unspilled Python outputs above this threshold are spilled to disk during compaction.
UNSPILLED_EVICT_FLOOR_CHARS = 6000

#: Stale unspilled tool/error outputs above this threshold are soft-pruned before LLM compaction.
SOFT_PRUNE_FLOOR_CHARS = 1200

_SUPERSEDED_WORKSPACE_STATUS = "[superseded workspace status]"
_CONTEXT_UPDATE_PREFIXES: tuple[tuple[str, str], ...] = (
    ("[workspace status]\n", _SUPERSEDED_WORKSPACE_STATUS),
    ("[source outline, untrusted names]\n", "[superseded source outline]"),
    ("[context update: state]\n", "[superseded state update]"),
    ("[context update: active_plan]\n", "[superseded active_plan update]"),
    ("[context update: project_memory]\n", "[superseded project_memory update]"),
    ("[context update: active_skills]\n", "[superseded active_skills update]"),
)
_PROTECTED_FEEDBACK_PREFIXES: tuple[str, ...] = (
    "[workspace status]\n",
    "[context update:",
    "[Scoped directory instructions",
    "[superseded ",
)
_NOOP_BLOCK_CONTENTS = frozenset(
    {
        "(no repository instruction files found)",
        "(no active plan)",
        "(no project memory yet)",
    }
)


@dataclass(frozen=True)
class SoftPruneResult:
    """Summary of one zero-LLM-cost pre-compaction soft prune pass."""

    chars_saved: int
    events_pruned: int
    estimated_tokens_saved: int


def _is_noop_system_block(block: ResolvedBlock) -> bool:
    stripped = (block.content or "").strip()
    return not stripped or stripped in _NOOP_BLOCK_CONTENTS


def _stub(agent_name: str, output_id: str, original_chars: int) -> str:
    return (
        f"[evicted {agent_name} output id={output_id}; {original_chars} chars on disk; "
        f"recall with await self.ws.read_output('{output_id}', lines=(1, 100))]"
    )


def _candidate_fields(event: object) -> tuple[tuple[str, str], ...]:
    """(field, agent_name) pairs eligible for eviction on this event type."""

    name = type(event).__name__
    if name == "PythonOutput":
        return (("stdout", "tool"), ("stderr", "tool"))
    if name == "Error":
        return (("content", "error"),)
    if name == "Feedback":
        return (("content", "feedback"),)
    return ()


def _compact_superseded_deltas(manager: object, range_tags: list[str]) -> tuple[int, int]:
    """Collapse older status/context-delta snapshots in ``range_tags``, keeping each latest."""
    saved = 0
    pruned = 0
    for prefix, replacement in _CONTEXT_UPDATE_PREFIXES:
        matching_tags = [
            tag
            for tag in range_tags
            if (evt := manager.get(tag)) is not None  # type: ignore[attr-defined]
            and type(evt).__name__ == "Feedback"
            and isinstance(getattr(evt, "content", None), str)
            and evt.content.startswith(prefix)
        ]
        for tag in matching_tags[:-1]:
            evt = manager.get(tag)  # type: ignore[attr-defined]
            content = getattr(evt, "content", "")
            if len(content) > len(replacement) and manager.update(  # type: ignore[attr-defined]
                tag, content=replacement
            ):
                saved += len(content) - len(replacement)
                pruned += 1
    return saved, pruned


def _evict_range(
    manager: object,
    start_tag: str,
    end_tag: str,
    output_store: ToolOutputStore,
    *,
    store_unspilled_over_chars: int | None = None,
    prune_error_over_chars: int | None = None,
) -> tuple[int, int]:
    """Evict spilled/verbose fields in ``[start_tag..end_tag]``, returning ``(chars_saved, events_pruned)``."""

    keys = list(manager.keys())  # type: ignore[attr-defined]
    try:
        start_index = keys.index(start_tag)
        end_index = keys.index(end_tag)
    except ValueError:
        return 0, 0
    if end_index < start_index:
        start_index, end_index = end_index, start_index

    range_tags = keys[start_index : end_index + 1]
    saved, events_pruned = _compact_superseded_deltas(manager, range_tags)

    # Keep the newest copy of medium-sized results. Identical earlier copies
    # share one content-addressed backup. Never deduplicate user instructions.
    seen_outputs: set[str] = set()
    for tag in reversed(range_tags):
        event = manager.get(tag)  # type: ignore[attr-defined]
        if event is None:
            continue
        event_type = type(event).__name__
        is_python_output = event_type == "PythonOutput"
        if is_python_output and event.metadata.get("prefill_type") == "inspect_inputs":
            continue
        is_error = event_type == "Error"
        event_changed = False
        direct = (
            isinstance(event, ToolCallEvent)
            and event.name in {"ws_read", "ws_list", "ws_search", "tool_search"}
            and event.result is not None and event.result.result_status == ResultStatus.COMPLETE
        )
        fields = (("content", "tool"),) if direct else _candidate_fields(event)
        for field, source in fields:
            text = getattr(event.result if direct else event, field, None)
            if not isinstance(text, str) or text.startswith("[evicted "):
                continue
            if event_type == "Feedback" and text.startswith(_PROTECTED_FEEDBACK_PREFIXES):
                continue
            duplicate = False
            if source == "tool" and len(text) >= 320 and store_unspilled_over_chars is not None:
                duplicate = text in seen_outputs
                seen_outputs.add(text)
            has_spill_notice = (
                len(text) > EVICT_FLOOR_CHARS and _SPILL_NOTICE.search(text) is not None
            )
            should_spill_unspilled = (
                not has_spill_notice
                and (
                    (
                        (is_python_output or direct)
                        and store_unspilled_over_chars is not None
                        and len(text) > store_unspilled_over_chars
                    )
                    or (
                        is_error
                        and prune_error_over_chars is not None
                        and len(text) > prune_error_over_chars
                    )
                )
            )
            if not duplicate and not has_spill_notice and not should_spill_unspilled:
                continue
            output_id = output_store.store(text)
            stub = _stub(source, output_id, len(text))
            if len(stub) >= len(text):
                continue
            update = {"result": event.result.model_copy(update={"content": stub})} if direct else {field: stub}
            if manager.update(tag, **update):  # type: ignore[attr-defined]
                saved += len(text) - len(stub)
                event_changed = True
        if event_changed:
            events_pruned += 1
    return saved, events_pruned


def evict_spilled_outputs(
    manager: object,
    start_tag: str,
    end_tag: str,
    output_store: ToolOutputStore,
    *,
    store_unspilled_over_chars: int | None = None,
) -> int:
    """Replace large spilled tool outputs in ``[start_tag..end_tag]`` with stubs.

    When ``store_unspilled_over_chars`` is set, oversized unspilled
    ``PythonOutput`` fields are also persisted into ``output_store`` and
    replaced with recallable stubs.

    Returns the number of characters reclaimed from the model-visible history.
    Full text stays readable through the existing ToolOutputStore retention
    window; only the inline copy is dropped.
    """

    saved, _ = _evict_range(
        manager,
        start_tag,
        end_tag,
        output_store,
        store_unspilled_over_chars=store_unspilled_over_chars,
    )
    return saved


def soft_prune_stale_outputs(
    manager: object,
    start_tag: str,
    end_tag: str,
    output_store: ToolOutputStore,
    *,
    min_chars: int = SOFT_PRUNE_FLOOR_CHARS,
) -> SoftPruneResult:
    """Zero-LLM-cost pre-compaction pass over stale history ``[start_tag..end_tag]``.

    Compacts superseded workspace/context status deltas and replaces stale verbose
    tool/error outputs above ``min_chars`` with disk-backed ``self.ws.read_output``
    stubs so full details stay recallable without paying for an LLM summary call.
    """

    saved, events_pruned = _evict_range(
        manager,
        start_tag,
        end_tag,
        output_store,
        store_unspilled_over_chars=min_chars,
        prune_error_over_chars=min_chars,
    )
    return SoftPruneResult(
        chars_saved=saved,
        events_pruned=events_pruned,
        estimated_tokens_saved=saved // 4,
    )


def _rendered_messages_chars(messages: Any) -> int:
    """Approximate total character length of rendered provider request messages."""
    if not isinstance(messages, list | tuple):
        return 0
    total = 0
    for msg in messages:
        if isinstance(msg, dict):
            content = msg.get("content")
            if isinstance(content, str):
                total += len(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict):
                        total += len(str(part.get("text") or part.get("content") or ""))
                    elif isinstance(part, str):
                        total += len(part)
            tool_calls = msg.get("tool_calls")
            if isinstance(tool_calls, list):
                for tc in tool_calls:
                    if isinstance(tc, dict):
                        fn = tc.get("function")
                        if isinstance(fn, dict):
                            total += len(str(fn.get("arguments") or ""))
        else:
            content = getattr(msg, "content", None)
            if isinstance(content, str):
                total += len(content)
            for tc in getattr(msg, "tool_calls", None) or ():
                total += len(str(getattr(tc, "arguments", "") or ""))
    return total


def _partition_system_blocks(
    system_blocks: list[ResolvedBlock],
) -> tuple[list[ResolvedBlock], list[ResolvedBlock]]:
    static: list[ResolvedBlock] = []
    dynamic: list[ResolvedBlock] = []
    for block in system_blocks:
        (static if block.metadata.static else dynamic).append(block)
    return static, dynamic


def _markdown_concat_parts(
    blocks: list[ResolvedBlock], separator: str = "\n\n"
) -> tuple[str, list[MessagePart]]:
    pieces = [_markdown_system_block(block) for block in blocks]
    parts: list[MessagePart] = []
    for index, (block, rendered) in enumerate(zip(blocks, pieces, strict=True)):
        if index > 0:
            parts.append(TextPart(text=separator))
        parts.append(BlockPart(key=block.key, content=rendered))
    return separator.join(pieces), parts


class CachedMarkdownBlockFormatter(BlockFormatter):
    """Compact Markdown block formatter with static/dynamic cache partitioning."""

    @property
    def format_type(self) -> FormatType:
        return FORMAT_MARKDOWN

    def format_description(self) -> str:
        return (
            "Your prompt is organized in context blocks with markdown headers: "
            "`# Block Name`.\n"
            "Blocks produced by `self.context.set_dynamic()` carry an inline "
            '`{"expr": "..."}` annotation whose value is the Python expression '
            "re-evaluated each turn."
        )

    def format(self, blocks: list[ResolvedBlock]) -> list[RenderedMessage]:
        system_blocks = [
            block
            for block in blocks
            if block.role == Role.SYSTEM and not _is_noop_system_block(block)
        ]
        message_blocks = [block for block in blocks if block.role != Role.SYSTEM]

        static_blocks, dynamic_blocks = _partition_system_blocks(system_blocks)
        if not static_blocks:
            static_blocks = dynamic_blocks
            dynamic_blocks = []

        messages: list[RenderedMessage] = []
        if static_blocks:
            content, parts = _markdown_concat_parts(static_blocks)
            messages.append(RenderedMessage(role=Role.SYSTEM, content=content, parts=parts))

        messages.extend(
            _event_blocks_to_messages(
                message_blocks,
                wrap_content=_markdown_message_content,
            )
        )

        if dynamic_blocks:
            dynamic_rendered = [_markdown_system_block(block) for block in dynamic_blocks]
            separator = "\n\n"
            suffix_inner = separator.join(dynamic_rendered)
            suffix = f"<context>\n{suffix_inner}\n</context>"
            envelope_parts: list[MessagePart] = [TextPart(text="<context>\n")]
            for index, (block, rendered) in enumerate(
                zip(dynamic_blocks, dynamic_rendered, strict=True)
            ):
                if index > 0:
                    envelope_parts.append(TextPart(text=separator))
                envelope_parts.append(BlockPart(key=block.key, content=rendered))
            envelope_parts.append(TextPart(text="\n</context>"))

            messages.append(RenderedMessage(role=Role.METADATA, replay_message=CacheBoundary()))
            messages.append(
                RenderedMessage(
                    role=Role.USER,
                    content=suffix,
                    parts=envelope_parts,
                )
            )

        return messages


def _brief(text: str, limit: int) -> str:
    text = " ".join(redact_secrets(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


async def _checkpoint_evidence(agent: Any, events: list[tuple[str, Any]], limit: int) -> str:
    """Pin bounded facts independently of the narrative summary's accuracy."""
    from nooa.events import Message, Summary, Task
    from nooa.interactive import AgentMessage

    decisions: dict[str, None] = {}
    for _, event in events:
        if isinstance(event, (Message, AgentMessage)):
            lines = event.content.splitlines()
        elif isinstance(event, Task) and event.metadata.get("user_input"):
            lines = event.prompt.splitlines()
        elif isinstance(event, Summary):
            lines = (event.summary_text or "").splitlines()
        else:
            continue  # Never promote text from an arbitrary file or command to a decision.
        for line in lines:
            if match := re.match(r"^\s*(?:\*\*)?Decisions?(?:\*\*)?\s*[:—-]\s*(.+)", line, re.I):
                decision = _brief(match[1], 180)
                decisions.pop(decision, None)
                decisions[decision] = None

    plan = getattr(agent, "_active_plan_value", "") or ""
    journal = getattr(agent, "_journal", None)
    edits = journal.recent_edits() if journal is not None else []
    ledger = getattr(getattr(agent, "_coordinator", None), "verification", None)
    checks: dict[tuple[str, str], str] = {}
    if ledger is not None:
        for row in reversed(await ledger.snapshot()):
            command = row["command"]
            cwd = row.get("cwd") or ""
            label = command if not cwd or cwd == agent.workspace_root else f"{cwd}: {command}"
            checks.setdefault((command, cwd), f"{row['state']} {_brief(label, 135)}")
    sections: list[str] = []
    if decisions:
        sections.append("Decision: " + " / ".join(reversed(list(decisions)[-3:])))
    if edits:
        sections.append("Journal: " + ", ".join(_brief(path, 100) for path in edits))
    if checks:
        ordered = sorted(checks.values(), key=lambda text: text.startswith("passed "))
        sections.append("Checks at compaction: " + " | ".join(ordered[:5]))
    if plan and plan != "(no active plan)":
        sections.append("Plan: " + _brief(plan.removeprefix("## Active plan (.noah-code/plan.md)"), 300))
    if not sections:
        return ""
    share = max(1, (limit - len(sections)) // len(sections))
    return "\n".join(_brief(section, share) for section in sections)


class CodingSessionSummarizer(TokenBudgetSummarizer):
    """Preserve the durable working state needed to resume coding accurately."""

    config: Any
    _pending_task: asyncio.Task[Any] | None
    _pending_summary: str | None

    def __init__(self, agent: Any, *args: object, **kwargs: object) -> None:
        explicit_llm = kwargs.pop("llm", None)
        super().__init__(agent, *args, **kwargs)
        self._output_store: ToolOutputStore | None = None
        self.evicted_output_chars = 0
        self.soft_prune_passes = 0
        self._last_input_tokens = 0
        self._last_predictive_scan = 0
        self.soft_pruned_tokens = 0
        self._initial_llm: Any = self._llm
        if explicit_llm is not None:
            self.set_llm(explicit_llm)

    @classmethod
    def install(
        cls, agent: Any, *, config: Any = None, llm: Any = None, **kwargs: Any
    ) -> CodingSessionSummarizer:
        summarizer = cls(agent, config=config, llm=llm, **kwargs)
        if not hasattr(agent, "_summarizers"):
            agent._summarizers = []
        agent._summarizers.append(summarizer)
        return summarizer

    @hidden
    @no_trace
    def set_llm(self, llm: Any) -> None:
        super().set_llm(llm)
        self._initial_llm = llm

    @hidden
    @no_trace
    def _summary_llm(self) -> Any:
        override = self._summary_llm_override.get()
        if override is not None:
            return override
        if not self._inherits_parent_llm or self._llm is not self._initial_llm:
            return self._llm
        if self._target_agent is not None:
            return self._target_agent.llm
        return self._llm

    @hidden
    @no_trace
    def _schedule_summarization(self, start_tag: str, end_tag: str) -> None:
        """Evict spilled and oversized tool outputs first so the LLM compresses prose."""

        if self._output_store is not None and self.target_event_manager is not None:
            with contextlib.suppress(Exception):  # failed persistence leaves the field intact
                self.evicted_output_chars += evict_spilled_outputs(
                    self.target_event_manager,
                    start_tag,
                    end_tag,
                    self._output_store,
                    store_unspilled_over_chars=UNSPILLED_EVICT_FLOOR_CHARS,
                )
        self._reset_reads()
        super()._schedule_summarization(start_tag, end_tag)

    @hidden
    @no_trace
    def _reset_reads(self) -> None:
        history = getattr(self._target_agent, "_read_history", None)
        if history is not None:
            history.clear()

    @hidden
    @no_trace
    async def _run_summarization(
        self, history_markdown: str | None, start_tag: str, end_tag: str
    ) -> None:
        token = _in_summary_fork.set(True)
        try:
            await super()._run_summarization(history_markdown, start_tag, end_tag)
            if self._pending_summary is not None:
                try:
                    evidence = await _checkpoint_evidence(
                        self._target_agent, self._get_events_in_range(start_tag, end_tag),
                        min(1200, self.config.target_chars // 2),
                    )
                except Exception:
                    logger.warning("Could not refresh checkpoint evidence; retaining original events")
                    self._pending_summary = None
                else:
                    if evidence:
                        self._pending_summary = f"{self._pending_summary.rstrip()}\n\n{evidence}"
        finally:
            _in_summary_fork.reset(token)

    @hidden
    @no_trace
    async def _fork_after_call(self, ctx: Any, nxt: Any) -> Any:
        """Compact via LeanPredictStrategy instead of NOOA's tool-bearing request fork."""

        if _in_summary_fork.get() or self._pending_task is not None:
            return await nxt(ctx)
        if self.target_event_manager is None:
            return await nxt(ctx)

        tags_before = list(self.target_event_manager.keys())
        ctx = await nxt(ctx)

        if self._automatic_context_budget and getattr(ctx, "client", None) is not None:
            reserve = 0
            runtime = getattr(ctx, "runtime", None)
            truncation = getattr(runtime, "truncation_config", None)
            if truncation is not None:
                reserve = int(getattr(truncation, "response_reserve_tokens", 0) or 0)
            budget = context_budget(
                ctx.client,
                self._automatic_context_budget_percent,
                request_params=getattr(ctx, "params", None),
                fallback_reserve=reserve,
            )
            if budget is not None:
                self.config = self.config.model_copy(update={"max_tokens": budget})

        response = getattr(ctx, "response", None)
        usage = getattr(response, "usage", None) if response is not None else None
        input_tokens: int | None = None
        if isinstance(usage, dict):
            raw_input = usage.get("input_tokens") or usage.get("prompt_tokens")
            if raw_input is not None:
                input_tokens = int(raw_input)
        elif usage is not None:
            raw_input = getattr(usage, "input_tokens", None) or getattr(
                usage, "prompt_tokens", None
            )
            if raw_input is not None:
                input_tokens = int(raw_input)

        tags = tags_before or list(self.target_event_manager.keys())
        preserve = max(int(getattr(self.config, "preserve_recent", 0) or 0), 0)
        max_tokens = getattr(self.config, "max_tokens", None)
        if (
            _in_summary_fork.get()
            or self._pending_task is not None
            or input_tokens is None
            or max_tokens is None
            or len(tags) <= preserve
        ):
            return ctx

        if getattr(ctx, "filtered_history", False):
            self._warn_filtered_history()
            return ctx

        previous = self._last_input_tokens
        self._last_input_tokens = input_tokens
        if input_tokens < self._last_predictive_scan:
            self._last_predictive_scan = 0
        early = input_tokens <= max_tokens
        if early:
            efficiency = getattr(getattr(self._target_agent, "_config", None), "efficiency", None)
            growth = max(0, input_tokens - previous) if previous else 0
            # Forecast two requests ahead. Never pay for a summary before the
            # actual threshold, or repeatedly rewrite a stable cached prefix.
            if (
                not getattr(efficiency, "predictive_pruning", True)
                or input_tokens < max_tokens * 0.7
                or (input_tokens < max_tokens * 0.9 and input_tokens + 2 * growth < max_tokens)
                or input_tokens - self._last_predictive_scan < max_tokens * 0.05
            ):
                return ctx
            self._last_predictive_scan = input_tokens
        start_tag = tags[0]
        end_tag = tags[-(preserve + 1)] if preserve else tags[-1]

        # Zero-LLM-cost pre-compaction soft prune pass: evict stale verbose tool
        # outputs to disk-backed stubs first, skipping the LLM compaction call
        # entirely when reclaimed volume brings context back under budget.
        if self._output_store is not None:
            prune = SoftPruneResult(chars_saved=0, events_pruned=0, estimated_tokens_saved=0)
            with contextlib.suppress(Exception):  # failed persistence leaves history intact
                prune = soft_prune_stale_outputs(
                    self.target_event_manager,
                    start_tag,
                    end_tag,
                    self._output_store,
                )
            if prune.chars_saved > 0:
                self._reset_reads()
                self.evicted_output_chars += prune.chars_saved
                self.soft_prune_passes += 1
                prompt_chars = _rendered_messages_chars(getattr(ctx, "messages", None))
                if prompt_chars > 0:
                    saved_ratio = min(
                        1.0, prune.chars_saved / max(prompt_chars, prune.chars_saved)
                    )
                    tokens_saved = int(input_tokens * saved_ratio)
                else:
                    tokens_saved = prune.estimated_tokens_saved
                self.soft_pruned_tokens += tokens_saved
                estimated_after = max(0, input_tokens - tokens_saved)
                if estimated_after <= max_tokens:
                    logger.info(
                        "Pre-compaction soft prune reclaimed %d chars (~%d tokens, %d events); "
                        "skipping LLM compaction (%d -> ~%d <= %d)",
                        prune.chars_saved,
                        tokens_saved,
                        prune.events_pruned,
                        input_tokens,
                        estimated_after,
                        max_tokens,
                    )
                    return ctx

        if early:
            return ctx
        self._schedule_summarization(start_tag, end_tag)
        if self._pending_task is not None:
            try:
                await self._pending_task
            except Exception as exc:  # noqa: BLE001 - compaction is best-effort
                logger.warning("Automatic compaction failed; history is unchanged: %s", exc)
                self._pending_summary = None
            if self._pending_summary is None:
                self._pending_task = None
                self._pending_range = None
                self._pending_source = None
        return ctx

    @strategy(
        LeanPredictStrategy(PredictConfig(max_param_chars=None)),
        llm=lambda self: self._summary_llm(),
        context=ISOLATED_PREDICT_CONTEXT,
    )
    async def summarize(self, history_markdown: str, target_chars: int) -> str:
        """Compress `history_markdown` into a coding checkpoint of about {target_chars} chars.

        Use exactly these compact sections when they contain useful information:

        **Objective** — requested end state and explicit constraints.
        **Decisions** — architectural choices, assumptions, and rejected alternatives.
        **Files** — files read or changed and the important symbols/line areas.
        **Work** — completed edits and observed behavior, preserving exact identifiers.
        **Validation** — commands actually run and their exact pass/fail outcomes.
        **Blockers** — unresolved errors, approvals, missing input, or uncertainty.
        **Next** — concrete remaining steps in priority order.

        Preserve commands, paths, APIs, model names, error messages, numbers, and user
        corrections. Distinguish verified facts from hypotheses. Omit chatter, redundant tool
        output, superseded plans, and errors already fixed unless the fix affects later work.
        Never claim that a test or command passed unless the history records that result.
        """

        ...
