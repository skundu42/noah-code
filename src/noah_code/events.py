"""Host-facing event types for UI rendering."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from noah_code.redaction import safe_error_message


class HostEventKind(StrEnum):
    MESSAGE = "message"
    REASONING = "reasoning"
    TOOL_START = "tool_start"
    TOOL_FINISH = "tool_finish"
    SHELL_CHUNK = "shell_chunk"
    MODEL_STREAM = "model_stream"
    ERROR = "error"
    SUMMARY = "summary"
    STATUS = "status"
    STOP = "stop"
    DIFF_REVIEW = "diff_review"


class StatusNoticeKind(StrEnum):
    """Structured ``meta['kind']`` tags for NOOA 0.0.13 host/runtime notices."""

    LOOP_GUARD = "loop_guard"
    MEDIA_RECOVERY = "media_recovery"
    DEADLINE_HANDOVER = "deadline_handover"


@dataclass
class HostEvent:
    kind: HostEventKind
    text: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind == HostEventKind.ERROR:
            self.text = safe_error_message(self.text, limit=1200)

    @classmethod
    def status_notice(
        cls,
        text: str,
        *,
        notice_kind: StatusNoticeKind | str,
        detail: str | None = None,
        **meta: Any,
    ) -> HostEvent:
        """Create a redacted structured STATUS notice event for TUI/console UIs."""

        payload: dict[str, Any] = {"kind": str(notice_kind), **meta}
        if detail is not None:
            payload["detail"] = safe_error_message(detail, limit=1200)
        return cls(
            HostEventKind.STATUS,
            safe_error_message(text, limit=600),
            meta=payload,
        )
