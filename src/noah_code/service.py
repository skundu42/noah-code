"""Owned agent sessions and an authenticated HTTP/SSE transport (TCP and AF_UNIX).

The service is an adapter around AgentHost: it never implements tools, permissions,
or a second agent loop. Client connections can disappear without terminating work.
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import ctypes.util
import errno
import hmac
import json
import os
import socket
import stat
import struct
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from noah_code import __version__
from noah_code.approvals import ApprovalChoice, ApprovalRequest
from noah_code.commands import parse_slash
from noah_code.config import (
    REASONING_EFFORTS,
    ConfigError,
    NoahCodeConfig,
    PermissionRule,
    _load_project_toml,
    _project_config_path,
    load_config,
)
from noah_code.events import HostEvent, HostEventKind
from noah_code.host import AgentHost, HostResult
from noah_code.permission_modes import permission_mode_flags
from noah_code.redaction import redact_secrets, safe_error_message
from noah_code.sessions import SessionError, SessionEventRecord, SessionMeta, SessionStore
from noah_code.steer import SAFE_SLASH_WHILE_BUSY, STEER_QUEUE_CAP
from noah_code.workspace import Workspace, open_workspace

DAEMON_PROTOCOL_VERSION = 1

MAX_REQUEST_BYTES = 1_048_576
MAX_EVENT_TEXT = 32_000
MAX_PENDING_INTERACTIONS = 32

_UMASK_LOCK = threading.Lock()

# Explicit metadata allowlist for ServiceUI.render(). Arbitrary or private keys
# (e.g. provider credentials, MCP env vars, permission rules) are always dropped.
_ALLOWED_SCALAR_META_KEYS = frozenset(
    {
        # Core activity / stream / model metadata
        "activity_id",
        "tool",
        "state",
        "result_status",
        "stream",
        "source",
        "kind",
        "phase",
        "call_id",
        "model",
        "attempt",
        "error_type",
        # TUI / ConsoleUI rendering, status notices, themes, checkpoints
        "format",
        "detail",
        "reason",
        "theme",
        "enabled",
        "label",
        # Inline edit diffs
        "edit_diff",
        "diff_path",
        "added_lines",
        "removed_lines",
        # Tool cancellation / partial output / media / MCP metadata
        "cancelled",
        "partial",
        "partial_output",
        "partial_stdout",
        "partial_stderr",
        "media_count",
        "media_summary",
        "mcp_error_kind",
        "mcp_pool_alive",
        "mcp_server",
        "result_preview",
        "structured_content",
        # Loop guard / media recovery notice keys
        "action",
        "tool_name",
        "tool_call_id",
        "repeats",
        "window",
        "media_kind",
        "replaced_count",
        "total_recoveries",
        "error",
        # Subagent roster keys
        "id",
        "team_id",
        "agent",
        "title",
        "current_action",
        "step_count",
        "isolated",
        "workflow",
        "duration",
        "prompt",
        "readonly",
        # Background job / deadline handover keys
        "job_id",
        "job_kind",
        "name",
        "terminal",
        "command",
        "timeout",
    }
)

_SCALAR_META_LIMITS: dict[str, int] = {
    "edit_diff": 16_000,
    "detail": 4_000,
    "partial_stdout": 4_000,
    "partial_stderr": 4_000,
    "result_preview": 2_000,
    "command": 1_000,
    "prompt": 1_000,
    "error": 2_000,
}

_CHECKPOINT_META_KEYS = frozenset({"ref", "commit", "seq", "label", "timestamp", "created_at"})

_SENSITIVE_RAW_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "password",
        "passwd",
        "secret",
        "token",
        "access_token",
        "refresh_token",
        "private_key",
        "client_secret",
        "cookie",
        "credentials",
        "credential",
        "env",
        "headers",
        "permission_rules",
    }
)


class ServiceError(Exception):
    """A bounded, client-facing service error."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def _peer_uid_from_socket(sock: socket.socket) -> int | None:
    """Return the kernel-verified peer UID for a connected AF_UNIX socket."""

    if sock.family != socket.AF_UNIX:
        return None
    if sys.platform == "darwin":
        # macOS <sys/ucred.h>: SOL_LOCAL=0, LOCAL_PEERCRED=0x001, struct xucred (76 bytes)
        try:
            raw = sock.getsockopt(0, 0x001, 76)
            if len(raw) >= 8:
                version, uid = struct.unpack_from("=II", raw, 0)
                if version == 0:
                    return int(uid)
        except OSError:
            pass
        # Fallback: libc.getpeereid(fd, &euid, &egid)
        try:
            libc_name = ctypes.util.find_library("c")
            if libc_name:
                libc = ctypes.CDLL(libc_name)
                euid = ctypes.c_uint32()
                egid = ctypes.c_uint32()
                if libc.getpeereid(sock.fileno(), ctypes.byref(euid), ctypes.byref(egid)) == 0:
                    return int(euid.value)
        except (OSError, AttributeError, ValueError):
            pass
        return None
    if sys.platform.startswith("linux"):
        so_peercred = getattr(socket, "SO_PEERCRED", 17)
        cred_fmt = "=iII"
        cred_size = struct.calcsize(cred_fmt)
        try:
            raw = sock.getsockopt(socket.SOL_SOCKET, so_peercred, cred_size)
            if len(raw) >= cred_size:
                _pid, uid, _gid = struct.unpack(cred_fmt, raw[:cred_size])
                return int(uid)
        except OSError:
            return None
    # Generic BSD fallback via getpeereid
    try:
        libc_name = ctypes.util.find_library("c")
        if libc_name:
            libc = ctypes.CDLL(libc_name)
            euid = ctypes.c_uint32()
            egid = ctypes.c_uint32()
            if libc.getpeereid(sock.fileno(), ctypes.byref(euid), ctypes.byref(egid)) == 0:
                return int(euid.value)
    except (OSError, AttributeError, ValueError):
        pass
    return None


def _summary(meta: SessionMeta) -> dict[str, Any]:
    # Never serialize the entire configuration or remembered permission rules.
    return {
        key: getattr(meta, key)
        for key in (
            "session_id",
            "workspace_path",
            "title",
            "mode",
            "model",
            "created_at",
            "updated_at",
        )
    }


def _redact_bounded_string(value: str, limit: int = 2_000) -> str:
    return redact_secrets(value)[:limit]


def _serialize_diff_file(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        get = item.get
    else:
        get = lambda key, default=None: getattr(item, key, default)  # noqa: E731
    revision = get("revision")
    return {
        "path": _redact_bounded_string(str(get("path", "")), 500),
        "scope": str(get("scope", "unstaged"))[:32],
        "status": str(get("status", "modified"))[:32],
        "additions": int(get("additions", 0) or 0),
        "deletions": int(get("deletions", 0) or 0),
        "diagnostics": _redact_bounded_string(str(get("diagnostics", "pending")), 500),
        "patch": _redact_bounded_string(str(get("patch", "")), 80_000),
        "loaded": bool(get("loaded", False)),
        "captured_at": float(get("captured_at", 0.0) or 0.0),
        "truncated": bool(get("truncated", False)),
        "revision": str(revision)[:128] if revision is not None else None,
    }


def _serialize_diff_review(review: Any) -> dict[str, Any]:
    if isinstance(review, dict):
        raw_files = review.get("files") or []
        captured_at = float(review.get("captured_at", 0.0) or 0.0)
    else:
        raw_files = getattr(review, "files", None) or []
        captured_at = float(getattr(review, "captured_at", 0.0) or 0.0)
    files = [_serialize_diff_file(item) for item in list(raw_files)[:200]]
    return {
        "captured_at": captured_at,
        "additions": sum(int(item["additions"]) for item in files),
        "deletions": sum(int(item["deletions"]) for item in files),
        "files": files,
    }


def _sanitize_meta(raw_meta: dict[str, Any]) -> dict[str, Any]:
    """Filter event metadata to the explicit allowlist with size caps and redaction."""

    sanitized: dict[str, Any] = {}
    for key, value in raw_meta.items():
        if key in _ALLOWED_SCALAR_META_KEYS:
            if isinstance(value, str):
                limit = _SCALAR_META_LIMITS.get(key, 2_000)
                sanitized[key] = _redact_bounded_string(value, limit)
            elif isinstance(value, (int, float, bool)) or value is None:
                sanitized[key] = value
        elif key == "checkpoint" and isinstance(value, dict):
            cp: dict[str, Any] = {}
            for cp_key, cp_val in value.items():
                if cp_key not in _CHECKPOINT_META_KEYS:
                    continue
                if isinstance(cp_val, str):
                    cp[cp_key] = _redact_bounded_string(cp_val, 500)
                elif isinstance(cp_val, (int, float, bool)) or cp_val is None:
                    cp[cp_key] = cp_val
            sanitized["checkpoint"] = cp
        elif key == "diff_paths" and isinstance(value, (list, tuple)):
            sanitized["diff_paths"] = [
                _redact_bounded_string(str(entry), 500) for entry in list(value)[:32]
            ]
        elif key == "edit_diffs" and isinstance(value, (list, tuple)):
            entries: list[dict[str, Any]] = []
            for entry in list(value)[:16]:
                if not isinstance(entry, dict):
                    continue
                entries.append(
                    {
                        "path": _redact_bounded_string(str(entry.get("path", "")), 500),
                        "edit_diff": _redact_bounded_string(
                            str(entry.get("edit_diff", "")), 8_000
                        ),
                        "added_lines": int(entry.get("added_lines", 0) or 0),
                        "removed_lines": int(entry.get("removed_lines", 0) or 0),
                    }
                )
            sanitized["edit_diffs"] = entries
        elif key == "captured_media" and isinstance(value, (list, tuple)):
            media_entries: list[dict[str, str]] = []
            for entry in list(value)[:16]:
                if not isinstance(entry, dict):
                    continue
                media_entries.append(
                    {
                        "kind": str(entry.get("kind", "image"))[:64],
                        "format": str(entry.get("format", ""))[:64],
                    }
                )
            sanitized["captured_media"] = media_entries
        elif key == "review" and value is not None and (
            isinstance(value, dict) or hasattr(value, "files")
        ):
            sanitized["review"] = _serialize_diff_review(value)
    return sanitized


def _sanitize_raw_payload(value: Any, *, depth: int = 0) -> Any:
    """Recursively sanitize a raw SessionEventRecord payload for TUI replay."""

    if depth > 8:
        return "…"
    if value is None or isinstance(value, (int, float, bool)):
        return value
    if isinstance(value, str):
        return _redact_bounded_string(value, MAX_EVENT_TEXT)
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in list(value.items())[:256]:
            key_str = str(k)
            if key_str.lower() in _SENSITIVE_RAW_KEYS:
                continue
            cleaned[key_str] = _sanitize_raw_payload(v, depth=depth + 1)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [_sanitize_raw_payload(item, depth=depth + 1) for item in list(value)[:256]]
    return _redact_bounded_string(str(value), 2_000)


def _history_event(record: SessionEventRecord) -> dict[str, Any] | None:
    """Project transcript fields; never expose raw provider/debug event payloads."""
    source = record.payload
    payload: dict[str, Any]
    if record.event_type == "Task":
        payload = {"prompt": str(source.get("prompt", ""))}
    elif record.event_type in {"Message", "AgentMessage", "AssistantEvent", "Reasoning"}:
        payload = {"content": str(source.get("content", ""))}
    elif record.event_type == "Summary":
        payload = {"content": str(source.get("content", source.get("summary", "")))}
    elif record.event_type == "Error":
        payload = {"content": safe_error_message(str(source.get("content", "")), limit=4000)}
    elif record.event_type == "ToolCallEvent":
        result = source.get("result")
        result = result if isinstance(result, dict) else {}
        payload = {
            "name": str(source.get("name", "tool")),
            "result": {
                "result_status": str(result.get("result_status", "recorded")),
            },
        }
        if error := result.get("error"):
            payload["result"]["error"] = safe_error_message(str(error), limit=4000)
    else:
        return None
    return {
        "insertion_order": record.insertion_order,
        "event_id": record.event_id,
        "event_type": record.event_type,
        "payload": payload,
    }


def _history_event_raw(record: SessionEventRecord) -> dict[str, Any]:
    """Serialize a full SessionEventRecord with secret scrubbing for TUI transcript/timeline."""
    return {
        "insertion_order": record.insertion_order,
        "event_id": record.event_id,
        "event_type": record.event_type,
        "payload": _sanitize_raw_payload(record.payload),
    }


def _json_safe_value(value: Any, *, depth: int = 0) -> Any:
    if depth > 8:
        return str(value)[:500]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe_value(v, depth=depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe_value(item, depth=depth + 1) for item in value]
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        with contextlib.suppress(Exception):
            return _json_safe_value(to_dict(), depth=depth + 1)
    if is_dataclass(value) and not isinstance(value, type):
        with contextlib.suppress(Exception):
            return _json_safe_value(asdict(value), depth=depth + 1)
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        with contextlib.suppress(Exception):
            return _json_safe_value(model_dump(), depth=depth + 1)
    return str(value)


def _serialize_todo(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return {str(k): _json_safe_value(v) for k, v in item.items()}
    if is_dataclass(item) and not isinstance(item, type):
        return _json_safe_value(asdict(item))
    return {
        "id": str(getattr(item, "id", "")),
        "title": str(getattr(item, "title", "")),
        "status": str(getattr(item, "status", "pending")),
        "notes": str(getattr(item, "notes", "")),
        "priority": str(getattr(item, "priority", "")),
    }


def _serialize_mcp_info(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return {
            "name": str(item.get("name", "")),
            "transport": str(item.get("transport", "")),
            "target": _redact_bounded_string(str(item.get("target", "")), 500),
            "source": str(item.get("source", "")),
        }
    return {
        "name": str(getattr(item, "name", "")),
        "transport": str(getattr(item, "transport", "")),
        "target": _redact_bounded_string(str(getattr(item, "target", "")), 500),
        "source": str(getattr(item, "source", "")),
    }


def _serialize_mcp_preset(preset: Any) -> dict[str, Any]:
    if isinstance(preset, dict):
        return {
            "key": str(preset.get("key", "")),
            "label": str(preset.get("label", "")),
            "transport": str(preset.get("transport", "")),
            "target": str(preset.get("target", "")),
            "description": str(preset.get("description", "")),
            "env_var": preset.get("env_var"),
        }
    return {
        "key": str(getattr(preset, "key", "")),
        "label": str(getattr(preset, "label", "")),
        "transport": str(getattr(preset, "transport", "")),
        "target": str(getattr(preset, "target", "")),
        "description": str(getattr(preset, "description", "")),
        "env_var": getattr(preset, "env_var", None),
    }


def _effective_permission_mode(config: Any) -> str:
    if bool(getattr(config, "yolo", False)):
        return "yolo"
    if bool(getattr(config, "auto_approve", False)):
        return "auto"
    return "normal"


def _requested_permission_mode(overrides: dict[str, Any] | None) -> str | None:
    if not overrides:
        return None
    pm = overrides.get("permission_mode")
    ps = overrides.get("permissions")
    if pm is not None and ps is not None and pm != ps:
        raise ServiceError("conflicting permission_mode and permissions overrides")
    raw_mode = pm if pm is not None else ps
    has_auto = "auto_approve" in overrides and overrides["auto_approve"] is not None
    has_yolo = "yolo" in overrides and overrides["yolo"] is not None
    if has_auto and not isinstance(overrides["auto_approve"], bool):
        raise ServiceError("auto_approve must be a boolean")
    if has_yolo and not isinstance(overrides["yolo"], bool):
        raise ServiceError("yolo must be a boolean")
    if raw_mode is not None:
        if not isinstance(raw_mode, str) or raw_mode not in {"normal", "auto", "yolo"}:
            raise ServiceError("permission_mode must be normal, auto, or yolo")
        expected = permission_mode_flags(raw_mode)
        if has_auto and overrides["auto_approve"] != expected["auto_approve"]:
            raise ServiceError("conflicting permission_mode and auto_approve overrides")
        if has_yolo and overrides["yolo"] != expected["yolo"]:
            raise ServiceError("conflicting permission_mode and yolo overrides")
        return raw_mode
    if not has_auto and not has_yolo:
        return None
    auto_val = bool(overrides.get("auto_approve", False))
    yolo_val = bool(overrides.get("yolo", False))
    if yolo_val:
        return "yolo"
    if auto_val:
        return "auto"
    return "normal"


def _apply_session_overrides(config: NoahCodeConfig, overrides: dict[str, Any]) -> None:
    """Validate and apply explicit per-session overrides to an isolated NoahCodeConfig."""

    if not isinstance(overrides, dict):
        raise ServiceError("overrides must be an object")

    allowed_keys = {
        "model",
        "lightweight_model",
        "mode",
        "reasoning_effort",
        "permission_mode",
        "permissions",
        "auto_approve",
        "yolo",
        "max_iterations",
        "unsafe_inprocess_code_execution",
        "ui",
        "efficiency",
        "efficiency_profile",
        "sampling",
        "budget",
        "extra_permission_rules",
        "mcp_servers",
    }
    unknown = sorted(str(k) for k in overrides if k not in allowed_keys)
    if unknown:
        raise ServiceError(f"unsupported override key(s): {', '.join(unknown)}")

    if "model" in overrides and overrides["model"] is not None:
        model = overrides["model"]
        if not isinstance(model, str) or not model.strip() or any(c.isspace() for c in model):
            raise ServiceError("overrides.model must be a non-empty string without whitespace")
        config.model = model.strip()

    if "lightweight_model" in overrides:
        lm = overrides["lightweight_model"]
        if lm is not None and (
            not isinstance(lm, str) or not lm.strip() or any(c.isspace() for c in lm)
        ):
            raise ServiceError(
                "overrides.lightweight_model must be null or a non-empty string without whitespace"
            )
        config.lightweight_model = lm.strip() if isinstance(lm, str) else None

    if "mode" in overrides and overrides["mode"] is not None:
        mode = overrides["mode"]
        if not isinstance(mode, str) or mode not in {"build", "plan"}:
            raise ServiceError("overrides.mode must be 'build' or 'plan'")
        config.mode = mode  # type: ignore[assignment]

    if "reasoning_effort" in overrides and overrides["reasoning_effort"] is not None:
        effort = overrides["reasoning_effort"]
        if not isinstance(effort, str) or effort not in REASONING_EFFORTS:
            raise ServiceError(
                "overrides.reasoning_effort must be one of: " + ", ".join(REASONING_EFFORTS)
            )
        config.reasoning_effort = effort

    perm_mode = _requested_permission_mode(overrides)
    if perm_mode is not None:
        flags = permission_mode_flags(perm_mode)
        config.auto_approve = flags["auto_approve"]
        config.yolo = flags["yolo"]

    if "max_iterations" in overrides:
        mi = overrides["max_iterations"]
        if mi is not None and (isinstance(mi, bool) or not isinstance(mi, int) or mi < 1):
            raise ServiceError("overrides.max_iterations must be a positive integer or null")
        config.max_iterations = mi

    if "unsafe_inprocess_code_execution" in overrides and (
        overrides["unsafe_inprocess_code_execution"] is not None
    ):
        unsafe = overrides["unsafe_inprocess_code_execution"]
        if not isinstance(unsafe, bool):
            raise ServiceError("overrides.unsafe_inprocess_code_execution must be a boolean")
        config.unsafe_inprocess_code_execution = unsafe

    if "ui" in overrides and overrides["ui"] is not None:
        ui_ov = overrides["ui"]
        if not isinstance(ui_ov, dict):
            raise ServiceError("overrides.ui must be an object")
        for key, value in ui_ov.items():
            if key == "frontend" and value in {"tui", "console"}:
                config.ui.frontend = value
            elif key == "animations" and isinstance(value, bool):
                config.ui.animations = value
            elif key == "show_reasoning" and isinstance(value, bool):
                config.ui.show_reasoning = value
            elif key == "markdown" and isinstance(value, bool):
                config.ui.markdown = value
            elif key == "theme" and isinstance(value, str) and value.strip():
                config.ui.theme = value.strip().lower()
            else:
                raise ServiceError(f"invalid overrides.ui.{key}")

    if "efficiency_profile" in overrides and overrides["efficiency_profile"] is not None:
        prof = overrides["efficiency_profile"]
        if not isinstance(prof, str) or prof not in {"fast", "balanced", "deep"}:
            raise ServiceError("overrides.efficiency_profile must be fast, balanced, or deep")
        config.efficiency.profile = prof  # type: ignore[assignment]

    if "efficiency" in overrides and overrides["efficiency"] is not None:
        eff = overrides["efficiency"]
        if not isinstance(eff, dict):
            raise ServiceError("overrides.efficiency must be an object")
        if "profile" in eff:
            if eff["profile"] not in {"fast", "balanced", "deep"}:
                raise ServiceError("overrides.efficiency.profile must be fast, balanced, or deep")
            config.efficiency.profile = eff["profile"]
        if "strategy" in eff:
            if eff["strategy"] not in {"lean", "standard"}:
                raise ServiceError("overrides.efficiency.strategy must be lean or standard")
            config.efficiency.strategy = eff["strategy"]
        if "lazy_mcp" in eff:
            if not isinstance(eff["lazy_mcp"], bool):
                raise ServiceError("overrides.efficiency.lazy_mcp must be a boolean")
            config.efficiency.lazy_mcp = eff["lazy_mcp"]

    if "sampling" in overrides and overrides["sampling"] is not None:
        samp = overrides["sampling"]
        if not isinstance(samp, dict):
            raise ServiceError("overrides.sampling must be an object")
        try:
            config.sampling = config.sampling.model_validate(
                {**config.sampling.model_dump(), **samp}
            )
        except Exception as exc:
            raise ServiceError(f"invalid overrides.sampling: {safe_error_message(exc)}") from exc

    if "budget" in overrides and overrides["budget"] is not None:
        bud = overrides["budget"]
        if not isinstance(bud, dict):
            raise ServiceError("overrides.budget must be an object")
        try:
            config.budget = config.budget.model_validate({**config.budget.model_dump(), **bud})
        except Exception as exc:
            raise ServiceError(f"invalid overrides.budget: {safe_error_message(exc)}") from exc

    if "extra_permission_rules" in overrides and overrides["extra_permission_rules"] is not None:
        raw_rules = overrides["extra_permission_rules"]
        if not isinstance(raw_rules, list):
            raise ServiceError("overrides.extra_permission_rules must be a list")
        parsed_rules: list[PermissionRule] = []
        for entry in raw_rules:
            if not isinstance(entry, dict):
                raise ServiceError("each permission rule must be an object")
            try:
                parsed_rules.append(PermissionRule.model_validate(entry))
            except Exception as exc:
                raise ServiceError(f"invalid permission rule: {safe_error_message(exc)}") from exc
        config.permission_rules = [*config.permission_rules, *parsed_rules]


def _check_reattach_compatibility(
    existing: ServiceSession,
    workspace: Workspace,
    *,
    overrides: dict[str, Any] | None = None,
    mcp_servers: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Reject workspace mismatch, MCP mutation, or silent permission escalation on reattach."""

    if existing.host.workspace.root != workspace.root:
        raise ServiceError("session belongs to a different workspace", 409)
    if mcp_servers:
        raise ServiceError("close the active session before changing MCP servers", 409)
    if not overrides:
        return
    if overrides.get("mcp_servers"):
        raise ServiceError("close the active session before changing MCP servers", 409)
    if overrides.get("extra_permission_rules"):
        raise ServiceError(
            "cannot alter permission rules on an already-open session; close and reopen instead",
            409,
        )
    existing_perm = _effective_permission_mode(getattr(existing.host, "config", None))
    requested_perm = _requested_permission_mode(overrides)
    if requested_perm is not None and requested_perm != existing_perm:
        raise ServiceError(
            f"cannot reattach session with different permission mode "
            f"({existing_perm} vs {requested_perm}); close and reopen instead",
            409,
        )
    req_unsafe = overrides.get("unsafe_inprocess_code_execution")
    if isinstance(req_unsafe, bool):
        existing_unsafe = bool(
            getattr(getattr(existing.host, "config", None), "unsafe_inprocess_code_execution", False)
        )
        if req_unsafe != existing_unsafe:
            raise ServiceError(
                "cannot change code-execution sandbox posture on an already-open session",
                409,
            )


class ServiceUI:
    """HostUI with bounded replay and interactions independent of connections."""

    def __init__(self, *, history_limit: int = 4096) -> None:
        if not 1 <= history_limit <= 10_000:
            raise ValueError("history_limit must be between 1 and 10000")
        self.events: deque[dict[str, Any]] = deque(maxlen=history_limit)
        self.sequence = 0
        self._max_consumed_sequence = 0
        self.changed = asyncio.Event()
        self.closed = False
        self.busy = False
        self.pending: dict[str, tuple[dict[str, Any], asyncio.Future[Any]]] = {}
        self.approval_handler: Callable[[ApprovalRequest], Awaitable[ApprovalChoice]] | None = None
        self.question_handler: Callable[[list[Any]], Awaitable[Any]] | None = None
        self._loop = asyncio.get_running_loop()
        self._wakeup: asyncio.Future[None] = self._loop.create_future()

    def _signal(self) -> None:
        wakeup = self._wakeup
        if not self.closed:
            self._wakeup = self._loop.create_future()
        if not wakeup.done():
            wakeup.set_result(None)
        self.changed.set()

    def publish(self, kind: str, **data: Any) -> None:
        if self.closed:
            return
        self.sequence += 1
        if kind == "model_stream" and self.events:
            tail = self.events[-1]
            tail_meta = tail.get("meta")
            new_meta = data.get("meta")
            if (
                tail["kind"] == "model_stream"
                and tail["sequence"] > self._max_consumed_sequence
                and isinstance(tail_meta, dict)
                and isinstance(new_meta, dict)
                and tail_meta.get("call_id") == new_meta.get("call_id")
                and tail_meta.get("phase") == new_meta.get("phase")
                and tail_meta.get("phase") in {"text", "reasoning"}
                and len(str(tail.get("text", ""))) + len(str(data.get("text", "")))
                <= MAX_EVENT_TEXT
            ):
                self.events[-1] = {
                    "sequence": self.sequence,
                    "kind": kind,
                    **data,
                    "text": str(tail.get("text", "")) + str(data.get("text", "")),
                }
                self._signal()
                return
        self.events.append({"sequence": self.sequence, "kind": kind, **data})
        self._signal()

    def render(self, event: HostEvent) -> None:
        # Event callbacks may originate in a tool's worker thread. Only the
        # owning event loop touches replay state and wakes stream consumers.
        meta = _sanitize_meta(event.meta if isinstance(event.meta, dict) else {})
        text = str(event.text)
        if str(event.kind) == "error":
            text = safe_error_message(text, limit=MAX_EVENT_TEXT)

        def emit() -> None:
            for start in range(0, max(len(text), 1), MAX_EVENT_TEXT):
                self.publish(str(event.kind), text=text[start : start + MAX_EVENT_TEXT], meta=meta)

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is self._loop:
            emit()
        elif not self._loop.is_closed():
            self._loop.call_soon_threadsafe(emit)

    def set_status(self, text: str) -> None:
        self.publish("status", text=text[:MAX_EVENT_TEXT])

    def set_busy(self, busy: bool) -> None:
        self.busy = busy
        self.publish("busy", busy=busy)

    async def prompt(self, status: str) -> None:
        raise RuntimeError("service prompts must be submitted through the API")

    async def ask_approval(self, request: ApprovalRequest) -> ApprovalChoice:
        if self.approval_handler is not None:
            return await self.approval_handler(request)
        decision = request.decision
        value = await self._interact(
            request.id,
            {
                "type": "approval",
                "category": str(decision.category),
                "target": decision.target[:MAX_EVENT_TEXT],
                "reason": decision.reason[:4000],
                "choices": [item.value for item in ApprovalChoice],
            },
        )
        return ApprovalChoice(value["choice"])

    async def ask_questions(self, prompts: list[Any]) -> Any:
        if self.question_handler is not None:
            return await self.question_handler(prompts)
        from noah_code.tools.question_tools import QuestionAnswer

        value = await self._interact(
            uuid.uuid4().hex,
            {
                "type": "question",
                "prompts": [asdict(prompt) for prompt in prompts],
            },
        )
        return QuestionAnswer(value["selections"], value["custom"])

    async def _interact(self, interaction_id: str, detail: dict[str, Any]) -> Any:
        if self.closed or len(self.pending) >= MAX_PENDING_INTERACTIONS:
            raise PermissionError("service interaction limit reached or session closed")
        future = self._loop.create_future()
        self.pending[interaction_id] = (detail, future)
        self.publish("interaction", interaction_id=interaction_id, **detail)
        resolved = False
        try:
            result = await future
            resolved = True
            return result
        finally:
            self.pending.pop(interaction_id, None)
            self.publish(
                "interaction_closed",
                interaction_id=interaction_id,
                reason="answered" if resolved else "cancelled",
            )

    def answer(self, interaction_id: str, answer: dict[str, Any]) -> None:
        item = self.pending.get(interaction_id)
        if item is None or item[1].done():
            raise ServiceError("interaction is no longer pending", 404)
        detail, future = item
        if detail["type"] == "approval":
            if answer.get("choice") not in {item.value for item in ApprovalChoice}:
                raise ServiceError("choice must be once, session, or reject")
            result = {"choice": answer["choice"]}
        else:
            selections, custom = answer.get("selections", []), answer.get("custom", "")
            available = {option for prompt in detail["prompts"] for option in prompt["options"]}
            if (
                not isinstance(selections, list)
                or len(selections) > 100
                or any(not isinstance(item, str) or item not in available for item in selections)
                or not isinstance(custom, str)
                or len(custom) > MAX_EVENT_TEXT
            ):
                raise ServiceError("invalid question answer")
            result = {"selections": selections, "custom": custom}
        future.set_result(result)

    async def stream(self, after: int = 0) -> AsyncIterator[dict[str, Any]]:
        if after < 0 or after > self.sequence:
            raise ServiceError("event cursor is outside this session's stream")
        while True:
            waiter = self._wakeup
            if self.events and after < self.events[0]["sequence"] - 1:
                after = self.events[0]["sequence"] - 1
                yield {"sequence": after, "kind": "replay_gap", "oldest_sequence": after + 1}
            for item in tuple(self.events):
                if item["sequence"] > after:
                    after = item["sequence"]
                    self._max_consumed_sequence = max(self._max_consumed_sequence, after)
                    yield item
            if self.closed:
                return
            if waiter.done():
                continue
            try:
                await asyncio.wait_for(asyncio.shield(waiter), timeout=15)
            except TimeoutError:
                yield {"sequence": after, "kind": "heartbeat"}

    def close(self) -> None:
        self.publish("session_closed")
        self.closed = True
        for _detail, future in self.pending.values():
            if not future.done():
                future.cancel()
        self._signal()


@dataclass
class ServiceSession:
    host: Any
    ui: ServiceUI
    meta: SessionMeta
    task: asyncio.Task[Any] | None = None
    request_id: str | None = None
    result: HostResult | None = None
    closed: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    attached_clients: set[str] = field(default_factory=set)
    _sse_connections: dict[str, int] = field(default_factory=dict)

    @property
    def active(self) -> bool:
        return self.task is not None and not self.task.done()

    def attach_client(self, client_id: str) -> None:
        cleaned = client_id.strip()
        if cleaned:
            self.attached_clients.add(cleaned)

    def detach_client(self, client_id: str) -> bool:
        cleaned = client_id.strip()
        if not cleaned:
            return False
        self._sse_connections.pop(cleaned, None)
        existed = cleaned in self.attached_clients
        self.attached_clients.discard(cleaned)
        return existed

    def attach_stream(self, client_id: str) -> None:
        self._sse_connections[client_id] = self._sse_connections.get(client_id, 0) + 1
        self.attached_clients.add(client_id)

    def detach_stream(self, client_id: str) -> None:
        remaining = self._sse_connections.get(client_id, 0) - 1
        if remaining <= 0:
            self._sse_connections.pop(client_id, None)
            self.attached_clients.discard(client_id)
        else:
            self._sse_connections[client_id] = remaining

    def snapshot(self) -> dict[str, Any]:
        return {
            **_summary(self.meta),
            "reasoning_effort": self.meta.reasoning_effort,
            "worktree_name": self.meta.worktree_name,
            "active": self.active,
            "busy": self.ui.busy,
            "request_id": self.request_id,
            "sequence": self.ui.sequence,
            "attached_clients": len(self.attached_clients),
            "interactions": [
                {"interaction_id": key, **detail}
                for key, (detail, future) in self.ui.pending.items()
                if not future.done()
            ],
            "result": asdict(self.result) if self.result is not None else None,
        }


def _resolve_workspace_config(
    target_root: Path,
    base_root: Path,
    base_config: NoahCodeConfig,
    *,
    overrides: dict[str, Any] | None = None,
) -> NoahCodeConfig:
    """Load project-specific config for target_root without leaking base privileges."""

    loaded = load_config(target_root)
    loaded.session_dir = base_config.session_dir
    if "tracing" in base_config.model_fields_set:
        loaded.tracing = base_config.tracing.model_copy(deep=True)
    if "model" in base_config.model_fields_set:
        base_proj_model = _load_project_toml(_project_config_path(base_root)).get("model")
        target_proj_model = _load_project_toml(_project_config_path(target_root)).get("model")
        if base_config.model != base_proj_model and target_proj_model is None:
            loaded.model = base_config.model
    # NEVER copy base_config.auto_approve or base_config.yolo across workspaces!
    if overrides:
        _apply_session_overrides(loaded, overrides)
    return loaded


class AgentService:
    """Own hosts until explicit close; transport disconnects do not cancel work."""

    def __init__(
        self,
        workspace: Workspace,
        config: NoahCodeConfig,
        *,
        host_factory: Callable[..., Any] = AgentHost,
        max_sessions: int = 8,
        history_limit: int = 4096,
        restrict_workspace: bool = False,
    ) -> None:
        if not 1 <= max_sessions <= 64:
            raise ValueError("max_sessions must be between 1 and 64")
        self.workspace, self.config = workspace, config
        self.store = SessionStore(config.session_dir)
        self.sessions: dict[str, ServiceSession] = {}
        self._host_factory = host_factory
        self.max_sessions = max_sessions
        self._max_sessions = max_sessions
        self._history_limit = history_limit
        self.restrict_workspace = restrict_workspace
        self._restrict_workspace = restrict_workspace
        self._lock = asyncio.Lock()
        self._closed = False
        self._last_activity_at: float = time.time()

    def touch_activity(self) -> None:
        self._last_activity_at = time.time()

    def daemon_stats(self) -> dict[str, Any]:
        """Live daemon accounting for /v1/daemon/health and idle auto-shutdown."""

        return {
            "active_turns": sum(1 for item in self.sessions.values() if item.active),
            "attached_clients": sum(len(item.attached_clients) for item in self.sessions.values()),
            "pending_interactions": sum(
                sum(1 for _detail, fut in item.ui.pending.values() if not fut.done())
                for item in self.sessions.values()
            ),
            "session_count": len(self.sessions),
            "last_activity_at": self._last_activity_at,
        }

    @staticmethod
    def _is_session_idle(candidate: ServiceSession) -> bool:
        return (
            not candidate.active
            and not candidate.ui.busy
            and not candidate.ui.pending
            and not candidate.lock.locked()
        )

    async def _evict_session_locked(self, sid: str, candidate: ServiceSession) -> None:
        candidate.closed = True
        self.sessions.pop(sid, None)
        try:
            await candidate.host.close()
        finally:
            candidate.ui.close()

    async def _evict_oldest_idle_locked(self) -> bool:
        # Prefer evicting idle sessions with no attached clients first.
        unattached = [
            (sid, item)
            for sid, item in self.sessions.items()
            if self._is_session_idle(item) and not item.attached_clients
        ]
        if unattached:
            sid, candidate = unattached[0]
            await self._evict_session_locked(sid, candidate)
            return True
        for sid, candidate in list(self.sessions.items()):
            if self._is_session_idle(candidate):
                await self._evict_session_locked(sid, candidate)
                return True
        return False

    def _find_workspace_session(self, workspace: Workspace) -> ServiceSession | None:
        for candidate in self.sessions.values():
            if not candidate.closed and candidate.host.workspace.root == workspace.root:
                return candidate
        return None

    async def open_or_attach_session(
        self,
        *,
        cwd: str | None = None,
        session_id: str | None = None,
        continue_session: bool = False,
        reattach_workspace: bool = False,
        reuse_idle: bool = False,
        force_new: bool = False,
        overrides: dict[str, Any] | None = None,
        mcp_servers: dict[str, dict[str, Any]] | None = None,
        client_id: str | None = None,
        approval_handler: Callable[[str, ApprovalRequest], Awaitable[ApprovalChoice]] | None = None,
    ) -> tuple[ServiceSession, bool]:
        """Open a new/persisted session or safely reattach to an already-open session."""

        async with self._lock:
            if self._closed:
                raise ServiceError("service is closed", 503)
            self.touch_activity()
            workspace = open_workspace(cwd or self.workspace.root)
            if self._restrict_workspace and not workspace.root.resolve().is_relative_to(
                self.workspace.root.resolve()
            ):
                raise ServiceError("workspace outside service root is not allowed", 403)

            if overrides is not None and not isinstance(overrides, dict):
                raise ServiceError("overrides must be an object")
            clean_overrides = dict(overrides) if overrides is not None else None
            merged_mcp = dict(mcp_servers) if mcp_servers is not None else None
            if clean_overrides and "mcp_servers" in clean_overrides:
                ov_mcp = clean_overrides.pop("mcp_servers")
                if ov_mcp is not None:
                    if not isinstance(ov_mcp, dict):
                        raise ServiceError("overrides.mcp_servers must be an object")
                    merged_mcp = {**(merged_mcp or {}), **ov_mcp}

            # 1. Explicit session_id already open -> reattach (with isolation checks).
            if session_id and session_id in self.sessions:
                existing = self.sessions[session_id]
                _check_reattach_compatibility(
                    existing,
                    workspace,
                    overrides=clean_overrides,
                    mcp_servers=merged_mcp,
                )
                if client_id:
                    existing.attach_client(client_id)
                return existing, True

            # 2. Existing open session in this workspace.
            ws_existing = self._find_workspace_session(workspace)
            if ws_existing is not None:
                should_reattach = (
                    not force_new
                    and session_id is None
                    and (
                        reattach_workspace
                        or continue_session
                        or (reuse_idle and self._is_session_idle(ws_existing))
                    )
                )
                if should_reattach:
                    _check_reattach_compatibility(
                        ws_existing,
                        workspace,
                        overrides=clean_overrides,
                        mcp_servers=merged_mcp,
                    )
                    if client_id:
                        ws_existing.attach_client(client_id)
                    return ws_existing, True

                # Evict an idle unattached session when caller explicitly asks for a new
                # session (force_new) or a specific different persisted session_id.
                other_clients = ws_existing.attached_clients - (
                    {client_id.strip()} if client_id and client_id.strip() else set()
                )
                can_evict = (
                    (force_new or session_id is not None)
                    and self._is_session_idle(ws_existing)
                    and not other_clients
                )
                if can_evict:
                    await self._evict_session_locked(ws_existing.meta.session_id, ws_existing)
                else:
                    raise ServiceError(
                        "workspace already active; close it or use a separate worktree",
                        409,
                    )

            # 3. Resolve continue_session when no session is currently open for workspace.
            resolved_session_id = session_id
            if resolved_session_id is None and continue_session and not force_new:
                latest = await asyncio.to_thread(self.store.latest_for_workspace, workspace)
                if latest is not None:
                    resolved_session_id = latest.session_id

            # 4. Enforce max_sessions capacity (evicting idle sessions if possible).
            if len(self.sessions) >= self.max_sessions:
                await self._evict_oldest_idle_locked()
            if len(self.sessions) >= self.max_sessions:
                raise ServiceError("active session limit reached; close a session first", 409)

            meta = (
                await asyncio.to_thread(self.store.load_meta, resolved_session_id)
                if resolved_session_id
                else None
            )
            if meta is not None:
                self.store.verify_workspace(meta, workspace)

            # 5. Build isolated per-session config (NEVER leaking base privileges).
            if workspace.root != self.workspace.root:
                config = await asyncio.to_thread(
                    _resolve_workspace_config,
                    workspace.root,
                    self.workspace.root,
                    self.config,
                    overrides=clean_overrides,
                )
            else:
                config = self.config.model_copy(deep=True)
                if clean_overrides:
                    _apply_session_overrides(config, clean_overrides)

            clean_mcp_servers: dict[str, Any] = {}
            if merged_mcp is not None:
                if not isinstance(merged_mcp, dict):
                    raise ServiceError("mcpServers must be an object")
                clean_mcp_servers = {
                    str(key): dict(value)
                    for key, value in merged_mcp.items()
                    if isinstance(value, dict)
                }
                if clean_mcp_servers:
                    config.efficiency.lazy_mcp = False

            session_store = (
                self.store
                if config.session_dir.expanduser().resolve() == self.store.session_dir
                else SessionStore(config.session_dir)
            )
            ui = ServiceUI(history_limit=self._history_limit)
            try:
                host = self._host_factory(
                    workspace,
                    config,
                    ui=ui,
                    session_meta=meta,
                    store=session_store,
                    client_mcp_servers=clean_mcp_servers or None,
                )
            except TypeError:
                host = self._host_factory(
                    workspace, config, ui=ui, session_meta=meta, store=session_store
                )
                if clean_mcp_servers and hasattr(host, "_client_mcp_servers"):
                    host._client_mcp_servers = clean_mcp_servers
            try:
                meta = await host.start()
                if approval_handler is not None:
                    bound_sid = meta.session_id
                    ui.approval_handler = lambda req: approval_handler(bound_sid, req)
                if (
                    clean_mcp_servers
                    and not set(clean_mcp_servers).issubset(host._mcp_attached)
                    and getattr(host, "_agent", None) is not None
                ):
                    from noah_code.mcp_setup import attach_mcp_server

                    for name, spec in clean_mcp_servers.items():
                        if name in host._mcp_attached:
                            continue
                        is_stdio = spec.get("transport") == "stdio" or bool(spec.get("command"))
                        trusted = (
                            bool(config.auto_approve or config.yolo)
                            if is_stdio
                            else bool(spec.get("trusted", True))
                        )
                        await attach_mcp_server(
                            host.agent,
                            name,
                            spec,
                            engine=host.agent.engine,
                            approvals=host.agent.approvals,
                            trusted=trusted,
                            startup=False,
                        )
                        host._mcp_attached.add(name)
                if clean_mcp_servers and not set(clean_mcp_servers).issubset(host._mcp_attached):
                    raise ServiceError("one or more requested MCP servers could not connect", 409)
            except BaseException:
                ui.close()
                with contextlib.suppress(Exception, asyncio.CancelledError):
                    await host.close()
                raise
            session = ServiceSession(host, ui, meta)
            if client_id:
                session.attach_client(client_id)
            self.sessions[meta.session_id] = session
            ui.publish("session_opened", session_id=meta.session_id)
            return session, False

    async def open_session(
        self,
        *,
        cwd: str | None = None,
        session_id: str | None = None,
        continue_session: bool = False,
        reattach_workspace: bool = False,
        reuse_idle: bool = False,
        force_new: bool = False,
        overrides: dict[str, Any] | None = None,
        mcp_servers: dict[str, dict[str, Any]] | None = None,
        client_id: str | None = None,
        approval_handler: Callable[[str, ApprovalRequest], Awaitable[ApprovalChoice]] | None = None,
    ) -> ServiceSession:
        session, _reattached = await self.open_or_attach_session(
            cwd=cwd,
            session_id=session_id,
            continue_session=continue_session,
            reattach_workspace=reattach_workspace,
            reuse_idle=reuse_idle,
            force_new=force_new,
            overrides=overrides,
            mcp_servers=mcp_servers,
            client_id=client_id,
            approval_handler=approval_handler,
        )
        return session

    def get(self, session_id: str) -> ServiceSession:
        session = self.sessions.get(session_id)
        if session is None or session.closed:
            raise ServiceError("session is not open; create or load it first", 404)
        return session

    async def list_sessions(
        self,
        *,
        cwd: str | None = None,
        recent: bool = False,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        workspace = open_workspace(cwd) if cwd else None
        if workspace is not None and self._restrict_workspace and (
            not workspace.root.resolve().is_relative_to(self.workspace.root.resolve())
        ):
            raise ServiceError("workspace outside service root is not allowed", 403)
        metas = await asyncio.to_thread(self.store.list_sessions, workspace)
        open_map = {sid: sess for sid, sess in self.sessions.items() if not sess.closed}
        cap = min(max(limit, 1), 200) if limit is not None else None

        def _enrich() -> list[dict[str, Any]]:
            meaningful: list[dict[str, Any]] = []
            abandoned: list[dict[str, Any]] = []
            for meta in metas:
                sid = meta.session_id
                open_sess = open_map.get(sid)
                preview = self.store.last_message_preview(sid)
                lock_owner = (
                    ""
                    if open_sess is not None
                    else self.store.session_lock_owner_label(sid, check_active=True)
                )
                row = {
                    **_summary(meta),
                    "reasoning_effort": meta.reasoning_effort,
                    "worktree_name": meta.worktree_name,
                    "repo_id": meta.repo_id,
                    "open": open_sess is not None,
                    "active": bool(open_sess.active) if open_sess is not None else False,
                    "attached_clients": (
                        len(open_sess.attached_clients) if open_sess is not None else 0
                    ),
                    "lock_owner": lock_owner,
                    "preview": preview,
                }
                if recent:
                    has_messages = bool(preview) or self.store.session_has_messages(sid)
                    if meta.title == "untitled" and not has_messages:
                        if open_sess is None:
                            abandoned.append(row)
                        continue
                    meaningful.append(row)
                    if cap is not None and len(meaningful) >= cap:
                        break
                else:
                    meaningful.append(row)
                    if cap is not None and len(meaningful) >= cap:
                        break
            if recent and not meaningful:
                return abandoned[:cap] if cap is not None else abandoned
            return meaningful[:cap] if cap is not None else meaningful

        return await asyncio.to_thread(_enrich)

    async def _rekey_session(
        self, previous_sid: str, session: ServiceSession, new_meta: SessionMeta
    ) -> None:
        async with self._lock:
            for key in [
                k for k, v in self.sessions.items() if v is session and k != new_meta.session_id
            ]:
                self.sessions.pop(key, None)
            self.sessions.pop(previous_sid, None)
            session.meta = new_meta
            self.sessions[new_meta.session_id] = session
        session.ui.publish(
            "session_changed",
            previous_session_id=previous_sid,
            session_id=new_meta.session_id,
            meta=_summary(new_meta),
            snapshot=session.snapshot(),
        )
        await self.publish_state_sync(session)

    async def build_state(self, session: ServiceSession) -> dict[str, Any]:
        """Build the cached TUI state snapshot without exposing secrets."""

        host = session.host
        host_meta = getattr(host, "meta", None)
        meta = (
            host_meta
            if host_meta is not None and host_meta.session_id == session.meta.session_id
            else session.meta
        )
        session.meta = meta
        agent = getattr(host, "_agent", None)
        mode = getattr(agent, "mode", None) or meta.mode

        usage_fn = getattr(host, "usage_snapshot", None)
        usage: dict[str, Any] = {}
        if callable(usage_fn):
            with contextlib.suppress(Exception):
                snap = usage_fn()
                usage = snap.to_dict() if hasattr(snap, "to_dict") else _json_safe_value(snap)

        todos: list[dict[str, Any]] = []
        if agent is not None:
            todos_obj = getattr(agent, "todos", None)
            list_todos = getattr(todos_obj, "list_todos", None)
            if callable(list_todos):
                with contextlib.suppress(Exception):
                    raw_todos = list_todos()
                    if isinstance(raw_todos, list):
                        todos = [_serialize_todo(item) for item in raw_todos]

        work_fn = getattr(host, "work_snapshot", None)
        work: dict[str, Any] = {"agents": [], "jobs": []}
        if callable(work_fn):
            with contextlib.suppress(Exception):
                raw_work = work_fn()
                if isinstance(raw_work, dict):
                    work = _json_safe_value(raw_work)

        context_fn = getattr(host, "context_snapshot", None)
        context_rows: list[dict[str, str]] = []
        if callable(context_fn):
            with contextlib.suppress(Exception):
                raw_ctx = await asyncio.to_thread(context_fn)
                if isinstance(raw_ctx, list):
                    context_rows = _json_safe_value(raw_ctx)

        skills_fn = getattr(host, "list_skill_infos", None)
        skills: list[dict[str, Any]] = []
        if callable(skills_fn):
            with contextlib.suppress(Exception):
                skills = [_json_safe_value(item) for item in skills_fn()]

        diag_fn = getattr(host, "skill_diagnostics", None)
        skill_diag: dict[str, Any] = {
            "conflicts": [],
            "notices": [],
            "conflict_count": 0,
            "notice_count": 0,
            "has_issues": False,
        }
        if callable(diag_fn):
            with contextlib.suppress(Exception):
                raw_diag = diag_fn()
                skill_diag = (
                    raw_diag.to_dict()
                    if hasattr(raw_diag, "to_dict")
                    else _json_safe_value(raw_diag)
                )

        mcp_health_fn = getattr(host, "mcp_server_health", None)
        mcp_health: dict[str, Any] = {}
        if callable(mcp_health_fn):
            with contextlib.suppress(Exception):
                mcp_health = _json_safe_value(mcp_health_fn())

        custom_cmds_raw = getattr(host, "_custom_commands", None)
        custom_commands: list[dict[str, Any]] = []
        if isinstance(custom_cmds_raw, dict):
            for cmd in custom_cmds_raw.values():
                custom_commands.append(
                    {
                        "name": str(getattr(cmd, "name", "")),
                        "description": str(getattr(cmd, "description", "")),
                        "mode": getattr(cmd, "mode", None),
                        "model": getattr(cmd, "model", None),
                        "source": str(getattr(cmd, "source", "")),
                    }
                )

        steer = getattr(host, "steer_queue", None)
        queue_items: list[dict[str, Any]] = []
        queue_snap: dict[str, Any] = {"count": 0, "preview": None}
        if steer is not None:
            queue_items = [
                {
                    "text": item.text,
                    "attach_paths": [str(p) for p in item.attach_paths],
                    "sequence": item.sequence,
                }
                for item in steer.items()
            ]
            queue_snap = steer.snapshot()

        pending_attaches_fn = getattr(host, "pending_attach_paths", None)
        if callable(pending_attaches_fn):
            pending_attaches = [str(p) for p in pending_attaches_fn()]
        else:
            pending_attaches = [str(p) for p in getattr(host, "_pending_attach_paths", ())]

        active_ctx_fn = getattr(host, "active_context_paths", None)
        active_context_paths = (
            [str(p) for p in active_ctx_fn()] if callable(active_ctx_fn) else []
        )

        # Undo / journal summary for _RemoteAgentProxy.journal
        journal = getattr(agent, "journal", None) if agent is not None else None
        latest_turn_dict: dict[str, Any] | None = None
        can_undo = False
        can_redo = False
        last_turn_reversible = False
        validate_undo_ok = False
        validate_undo_error: str | None = None
        if journal is not None:
            with contextlib.suppress(Exception):
                can_undo = bool(journal.can_undo())
            with contextlib.suppress(Exception):
                can_redo = bool(getattr(journal, "_redo", []))
            with contextlib.suppress(Exception):
                last_turn_reversible = bool(journal.last_turn_reversible())
            with contextlib.suppress(Exception):
                latest_turn = journal.latest_turn()
                if latest_turn is not None:
                    latest_turn_dict = {
                        "turn_id": str(getattr(latest_turn, "turn_id", "")),
                        "shell_may_bypass": bool(
                            getattr(latest_turn, "shell_may_bypass", False)
                        ),
                        "mutations": [
                            str(getattr(m, "path", ""))
                            for m in getattr(latest_turn, "mutations", ())
                        ],
                    }
            validate_fn = getattr(journal, "validate_undo", None)
            if callable(validate_fn):
                try:
                    await asyncio.to_thread(validate_fn)
                    validate_undo_ok = True
                except Exception as exc:
                    validate_undo_ok = False
                    validate_undo_error = safe_error_message(exc, limit=300)

        has_cp_fn = getattr(host, "has_git_checkpoint", None)
        cp_preview_fn = getattr(host, "checkpoint_undo_preview", None)
        undo_state = {
            "can_undo": can_undo,
            "can_redo": can_redo,
            "last_turn_reversible": last_turn_reversible,
            "has_git_checkpoint": bool(has_cp_fn()) if callable(has_cp_fn) else False,
            "checkpoint_undo_preview": cp_preview_fn() if callable(cp_preview_fn) else None,
            "latest_turn": latest_turn_dict,
            "validate_undo_ok": validate_undo_ok,
            "validate_undo_error": validate_undo_error,
        }

        checkpoints: list[dict[str, Any]] = []
        cp_manager = getattr(host, "_checkpoints", None)
        if cp_manager is not None and callable(getattr(cp_manager, "list", None)):
            with contextlib.suppress(Exception):
                checkpoints = _json_safe_value(await asyncio.to_thread(cp_manager.list))

        sandbox_fn = getattr(host, "sandbox_isolation_status", None)
        sandbox_status = (
            _json_safe_value(sandbox_fn()) if callable(sandbox_fn) else {}
        )

        harness_fn = getattr(host, "harness_metrics_snapshot", None)
        harness_metrics = (
            _json_safe_value(harness_fn()) if callable(harness_fn) else {}
        )

        verification_checks: list[dict[str, Any]] = []
        ws_obj = getattr(agent, "ws", None) if agent is not None else None
        ledger = getattr(ws_obj, "_verification", None) if ws_obj is not None else None
        if ledger is not None and callable(getattr(ledger, "snapshot", None)):
            with contextlib.suppress(Exception):
                verification_checks = _json_safe_value(await ledger.snapshot())

        status_prompt_fn = getattr(host, "status_prompt", None)
        status_prompt = status_prompt_fn() if callable(status_prompt_fn) else ""

        return {
            "meta": {
                **_summary(meta),
                "reasoning_effort": meta.reasoning_effort,
                "worktree_name": meta.worktree_name,
                "repo_id": meta.repo_id,
            },
            "mode": str(mode),
            "busy": bool(session.ui.busy or session.active),
            "active": bool(session.active),
            "attached_clients": len(session.attached_clients),
            "status_prompt": str(status_prompt),
            "permission_mode": _effective_permission_mode(getattr(host, "config", None)),
            "usage": usage,
            "todos": todos,
            "work": work,
            "context": context_rows,
            "skills": skills,
            "skill_diagnostics": skill_diag,
            "mcp_attached": sorted(str(x) for x in getattr(host, "_mcp_attached", ())),
            "mcp_errors": {
                str(k): _redact_bounded_string(str(v), 500)
                for k, v in (getattr(host, "_mcp_errors", {}) or {}).items()
            },
            "mcp_health": mcp_health,
            "custom_commands": custom_commands,
            "queue": {
                "paused": bool(getattr(host, "queue_paused", False)),
                "items": queue_items,
                "snapshot": queue_snap,
            },
            "pending_attaches": pending_attaches,
            "active_context_paths": active_context_paths,
            "undo": undo_state,
            "checkpoints": checkpoints,
            "sandbox_status": sandbox_status,
            "harness_metrics": harness_metrics,
            "verification_checks": verification_checks,
            "interactions": [
                {"interaction_id": key, **detail}
                for key, (detail, future) in session.ui.pending.items()
                if not future.done()
            ],
            "sequence": session.ui.sequence,
            "last_result": asdict(session.result) if session.result is not None else None,
        }

    async def publish_state_sync(self, session: ServiceSession) -> None:
        if session.closed or session.ui.closed:
            return
        with contextlib.suppress(Exception):
            state = await self.build_state(session)
            session.ui.publish("state_sync", state=state)

    def submit(self, session_id: str, prompt: str, *, queue: bool = False) -> dict[str, Any]:
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 256_000:
            raise ServiceError("prompt must contain 1 to 256000 characters")
        session = self.get(session_id)
        if session.closed:
            raise ServiceError("session is not open; create or load it first", 404)
        self.touch_activity()
        if session.active or session.lock.locked():
            if not queue:
                raise ServiceError("session is busy; use queue=true or cancel it", 409)
            if len(session.host.steer_queue.items()) >= STEER_QUEUE_CAP:
                raise ServiceError("prompt queue is full", 409)
            session.host.enqueue_steer(prompt)
            session.ui.publish("prompt_queued")
            return {"status": "queued", "request_id": session.request_id}
        if not queue:
            resume = getattr(session.host, "resume_queued_input", None)
            if callable(resume):
                resume()
            elif hasattr(session.host, "queue_paused"):
                session.host.queue_paused = False
        session.request_id = uuid.uuid4().hex
        session.result = None
        session.task = asyncio.create_task(self._run(session, prompt))
        return {"status": "running", "request_id": session.request_id}

    def _is_turn_starting_command(self, session: ServiceSession, name: str, args: str) -> bool:
        host = session.host
        if name == "team" and bool(args.strip()):
            return True
        if name == "queue" and args.strip() == "resume" and bool(host.steer_queue.items()):
            return True
        if name == "attach" and bool(args.strip()):
            return True
        if name == "compact":
            return True
        custom_cmds = getattr(host, "_custom_commands", None)
        if isinstance(custom_cmds, dict) and name in custom_cmds:
            return True
        skills_fn = getattr(host, "list_skill_infos", None)
        if callable(skills_fn):
            with contextlib.suppress(Exception):
                for info in skills_fn():
                    if getattr(info, "document_skill", False) and name in {
                        str(getattr(info, "name", "")).lower(),
                        str(getattr(info, "registry_name", "")).lower(),
                    }:
                        return True
        return False

    async def _run_command_turn(self, session: ServiceSession, line: str) -> HostResult:
        before_sid = session.meta.session_id
        try:
            action = await session.host.handle_line(line)
            last_res = getattr(session.host, "last_result", None)
            if isinstance(last_res, HostResult):
                session.result = last_res
            else:
                session.result = HostResult(
                    0,
                    "" if action != "exit" else "exit",
                    session.meta.session_id,
                    "completed",
                )
            if session.result.status == "failed":
                session.result.explanation = safe_error_message(session.result.explanation)
        except asyncio.CancelledError:
            session.result = HostResult(130, "cancelled", session.meta.session_id, "cancelled")
        except Exception as exc:
            session.result = HostResult(
                1, safe_error_message(exc), session.meta.session_id, "failed"
            )
            session.ui.publish("error", text=session.result.explanation)
        finally:
            self.touch_activity()

        after_meta = getattr(session.host, "meta", None)
        if after_meta is not None and after_meta.session_id != before_sid:
            await self._rekey_session(before_sid, session, after_meta)
        elif after_meta is not None:
            session.meta = after_meta

        assert session.result is not None
        await self.publish_state_sync(session)
        session.ui.publish(
            "turn_complete", request_id=session.request_id, result=asdict(session.result)
        )
        return session.result

    async def execute_command(
        self, session_id: str, line: str, *, queue: bool = False
    ) -> tuple[int, dict[str, Any]]:
        """Route a user line or slash command via host.handle_line() with busy-safe handling."""

        if not isinstance(line, str) or not line.strip() or len(line) > 256_000:
            raise ServiceError("line must contain 1 to 256000 characters")
        session = self.get(session_id)
        self.touch_activity()
        stripped = line.strip()
        slash = parse_slash(stripped)

        if slash is None:
            receipt = self.submit(session_id, stripped, queue=queue)
            return 202, {**receipt, "action": "continue", "session_id": session.meta.session_id}

        handle_line = getattr(session.host, "handle_line", None)
        if not callable(handle_line):
            raise ServiceError("session host does not support slash commands", 400)

        name, args = slash
        # While busy, allow SAFE_SLASH_WHILE_BUSY, /attach, /team, and /exit|/quit concurrently.
        if session.active or session.lock.locked():
            if name in SAFE_SLASH_WHILE_BUSY or name in {"attach", "team", "exit", "quit"}:
                action = await handle_line(stripped)
                await self.publish_state_sync(session)
                return 200, {
                    "status": "handled",
                    "action": action,
                    "session_id": session.meta.session_id,
                    "session_changed": False,
                }
            # Non-safe mutating slash commands are always blocked while a turn is running.
            session.ui.render(
                HostEvent(HostEventKind.STATUS, f"/{name} is blocked while a turn is running")
            )
            return 200, {
                "status": "handled",
                "action": "handled",
                "blocked": True,
                "session_id": session.meta.session_id,
                "session_changed": False,
            }

        # Idle session: turn-starting commands run asynchronously on session.task (202).
        if self._is_turn_starting_command(session, name, args):
            session.request_id = uuid.uuid4().hex
            session.result = None
            session.task = asyncio.create_task(self._run_command_turn(session, stripped))
            return 202, {
                "status": "running",
                "request_id": session.request_id,
                "action": "continue",
                "session_id": session.meta.session_id,
            }

        # Idle non-turn slash command: serialize under session.lock.
        async with session.lock:
            if session.closed:
                raise ServiceError("session is not open; create or load it first", 404)
            if session.active:
                raise ServiceError("session is busy", 409)
            before_sid = session.meta.session_id
            action = await handle_line(stripped)
            after_meta = getattr(session.host, "meta", None)
            changed = False
            if after_meta is not None and after_meta.session_id != before_sid:
                await self._rekey_session(before_sid, session, after_meta)
                changed = True
            elif after_meta is not None:
                session.meta = after_meta
                await self.publish_state_sync(session)
            else:
                await self.publish_state_sync(session)
            return 200, {
                "status": "handled",
                "action": action,
                "session_id": session.meta.session_id,
                "session_changed": changed,
                "snapshot": session.snapshot(),
            }

    def resume_queue(self, session_id: str) -> dict[str, Any]:
        session = self.get(session_id)
        if session.closed:
            raise ServiceError("session is not open; create or load it first", 404)
        self.touch_activity()
        resume = getattr(session.host, "resume_queued_input", None)
        if callable(resume):
            resume()
        elif hasattr(session.host, "queue_paused"):
            session.host.queue_paused = False
        if session.active or session.lock.locked():
            session.ui.publish("queue_resumed")
            return {"status": "resumed", "request_id": session.request_id}
        queued = session.host.steer_queue.pop()
        if queued is None:
            return {"status": "idle"}
        self._acknowledge_queued(session.host, queued)
        if queued.attach_paths and hasattr(session.host, "_pending_attach_paths"):
            session.host._pending_attach_paths.extend(queued.attach_paths)
        session.request_id = uuid.uuid4().hex
        session.result = None
        session.task = asyncio.create_task(self._run(session, queued.text))
        return {"status": "running", "request_id": session.request_id}

    @staticmethod
    def _acknowledge_queued(host: Any, item: Any) -> None:
        runtime = getattr(host, "_runtime", None)
        sequence = getattr(item, "sequence", None)
        if runtime is not None and sequence is not None:
            with contextlib.suppress(Exception):
                runtime.acknowledge_inbox(sequence)

    async def _run(self, session: ServiceSession, prompt: str | None) -> HostResult:
        try:
            current_prompt = prompt
            while True:
                result = (
                    await session.host.resume_interrupted_run()
                    if current_prompt is None
                    else await session.host.submit_prompt(current_prompt)
                )
                session.result = result or HostResult(0, session_id=session.meta.session_id)
                if session.result.status == "failed":
                    session.result.explanation = safe_error_message(session.result.explanation)
                    break
                if getattr(session.host, "queue_paused", False) or session.closed:
                    break
                queued = session.host.steer_queue.pop()
                if queued is None:
                    break
                self._acknowledge_queued(session.host, queued)
                if queued.attach_paths and hasattr(session.host, "_pending_attach_paths"):
                    session.host._pending_attach_paths.extend(queued.attach_paths)
                current_prompt = queued.text
        except asyncio.CancelledError:
            session.result = HostResult(130, "cancelled", session.meta.session_id, "cancelled")
        except Exception as exc:
            session.result = HostResult(
                1, safe_error_message(exc), session.meta.session_id, "failed"
            )
            session.ui.publish("error", text=session.result.explanation)
        finally:
            self.touch_activity()
        await self.publish_state_sync(session)
        session.ui.publish(
            "turn_complete", request_id=session.request_id, result=asdict(session.result)
        )
        assert session.result is not None
        return session.result

    def recover(self, session_id: str) -> dict[str, Any]:
        session = self.get(session_id)
        if session.closed:
            raise ServiceError("session is not open; create or load it first", 404)
        if session.active or session.lock.locked():
            raise ServiceError("session is busy", 409)
        self.touch_activity()
        session.request_id = uuid.uuid4().hex
        session.result = None
        session.task = asyncio.create_task(self._run(session, None))
        return {"status": "running", "request_id": session.request_id}

    async def cancel(self, session_id: str, *, request_id: str | None = None) -> bool:
        session = self.get(session_id)
        self.touch_activity()
        async with session.lock:
            if session.closed:
                return False
            if request_id is not None and session.request_id != request_id:
                return False
            if session.active:
                session.host.cancel_active_turn()
                assert session.task is not None
                session.task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await session.task
                if session.result is None:
                    # A just-created task can be cancelled before _run starts.
                    session.result = HostResult(130, "cancelled", session_id, "cancelled")
                    session.ui.publish(
                        "turn_complete",
                        request_id=session.request_id,
                        result=asdict(session.result),
                    )
                return True
            return False

    async def verify_restricted_session(self, target_sid: str) -> None:
        """Enforce restrict_workspace on operations targeting a session_id."""
        if not self._restrict_workspace:
            return
        meta = await asyncio.to_thread(self.store.load_meta, target_sid)
        target_root = Path(meta.workspace_path).expanduser().resolve()
        if not target_root.is_relative_to(self.workspace.root.resolve()):
            raise ServiceError("session outside service root is not allowed", 403)

    async def close_session(self, session_id: str) -> None:
        session = self.get(session_id)
        self.touch_activity()
        async with session.lock:
            if session.closed:
                return
            session.closed = True
            try:
                if session.active:
                    session.host.cancel_active_turn()
                    assert session.task is not None
                    session.task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await session.task
                await session.host.close()
            finally:
                session.attached_clients.clear()
                session._sse_connections.clear()
                session.ui.close()
                async with self._lock:
                    self.sessions.pop(session_id, None)
                    self.sessions.pop(session.meta.session_id, None)
                    for key in [k for k, v in self.sessions.items() if v is session]:
                        self.sessions.pop(key, None)

    async def close(self) -> None:
        async with self._lock:
            self._closed = True
            session_ids = list(self.sessions)
        results = await asyncio.gather(
            *(self.close_session(key) for key in session_ids),
            return_exceptions=True,
        )
        if any(isinstance(result, BaseException) for result in results):
            raise ServiceError("one or more sessions failed to close cleanly", 500)


def _require_str(data: dict[str, Any], key: str, *, allow_empty: bool = False) -> str:
    value = data.get(key)
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise ServiceError(f"{key} must be a non-empty string")
    return value


def _optional_str(data: dict[str, Any], key: str) -> str | None:
    if key not in data or data[key] is None:
        return None
    value = data[key]
    if not isinstance(value, str):
        raise ServiceError(f"{key} must be a string")
    return value


def _optional_bool(data: dict[str, Any], key: str, default: bool = False) -> bool:
    if key not in data or data[key] is None:
        return default
    value = data[key]
    if not isinstance(value, bool):
        raise ServiceError(f"{key} must be a boolean")
    return value


def _require_int(data: dict[str, Any], key: str) -> int:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ServiceError(f"{key} must be an integer")
    return value


def _optional_int(data: dict[str, Any], key: str) -> int | None:
    if key not in data or data[key] is None:
        return None
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ServiceError(f"{key} must be an integer")
    return value


class HTTPService:
    """Bounded HTTP/1.1 JSON requests and SSE over TCP or AF_UNIX, one request per connection."""

    def __init__(
        self,
        service: AgentService,
        token: str,
        *,
        verify_peer_uid: bool = False,
        on_shutdown: Callable[[], Awaitable[None]] | None = None,
        idle_timeout_seconds: float | None = None,
    ) -> None:
        if (
            not isinstance(token, str)
            or not 32 <= len(token) <= 1024
            or not token.isascii()
            or any(char.isspace() for char in token)
        ):
            raise ValueError("HTTP token must contain 32 to 1024 non-whitespace ASCII characters")
        self.service = service
        self._authorization = ("Bearer " + token).encode("ascii")
        self.server: asyncio.Server | None = None
        self._connections: set[asyncio.Task[Any]] = set()
        self._closing = False
        self._verify_peer_uid = verify_peer_uid
        self._on_shutdown = on_shutdown
        self._idle_timeout_seconds = idle_timeout_seconds
        self._started_at: float = time.time()
        self._socket_path: Path | None = None
        self._shutdown_requested = False
        self._shutdown_task: asyncio.Task[Any] | None = None

    async def start(self, host: str = "127.0.0.1", port: int = 0) -> HTTPService:
        if self.server is not None or self._closing:
            raise RuntimeError("HTTP service cannot be started twice")
        self._started_at = time.time()
        self.server = await asyncio.start_server(self._handle, host, port, limit=16_384)
        return self

    async def start_unix(
        self,
        socket_path: Path,
        *,
        verify_peer_uid: bool = True,
        on_shutdown: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        """Bind a 0600 AF_UNIX listener with stale-socket cleanup and peer-UID verification."""

        if self.server is not None or self._closing:
            raise RuntimeError("HTTP service cannot be started twice")
        path = Path(socket_path)
        parent = path.parent
        if os.path.lexists(parent):
            parent_stat = os.lstat(parent)
            if stat.S_ISLNK(parent_stat.st_mode):
                raise PermissionError(f"refusing symlink socket directory: {parent}")
            if not stat.S_ISDIR(parent_stat.st_mode):
                raise PermissionError(f"socket parent is not a directory: {parent}")
            if parent_stat.st_uid != os.getuid():
                raise PermissionError(f"socket directory owned by another user: {parent}")
            if stat.S_IMODE(parent_stat.st_mode) & 0o077:
                os.chmod(parent, 0o700)
        else:
            parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            parent_stat = os.lstat(parent)
            if stat.S_ISLNK(parent_stat.st_mode) or not stat.S_ISDIR(parent_stat.st_mode):
                raise PermissionError(f"refusing symlink socket directory: {parent}")
            if parent_stat.st_uid != os.getuid():
                raise PermissionError(f"socket directory owned by another user: {parent}")
            if stat.S_IMODE(parent_stat.st_mode) & 0o077:
                os.chmod(parent, 0o700)

        if os.path.lexists(path):
            existing_stat = os.lstat(path)
            if stat.S_ISLNK(existing_stat.st_mode) or not stat.S_ISSOCK(existing_stat.st_mode):
                raise OSError(f"refusing to unlink non-socket path: {path}")
            if existing_stat.st_uid != os.getuid():
                raise PermissionError(f"refusing to unlink socket owned by another user: {path}")
            # Probe whether another active daemon is still listening before unlinking.
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            probe.setblocking(False)
            try:
                probe.connect(str(path))
            except OSError as exc:
                if exc.errno in {errno.EINPROGRESS, errno.EALREADY}:
                    raise OSError(errno.EADDRINUSE, f"unix socket already active: {path}") from exc
                if exc.errno not in {errno.ECONNREFUSED, errno.ENOENT}:
                    raise
                path.unlink(missing_ok=True)
            else:
                raise OSError(errno.EADDRINUSE, f"unix socket already active: {path}")
            finally:
                with contextlib.suppress(OSError):
                    probe.close()

        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            with _UMASK_LOCK:
                old_umask = os.umask(0o177)
                try:
                    sock.bind(str(path))
                finally:
                    os.umask(old_umask)
            os.chmod(path, 0o600)
            sock.listen(128)
            sock.setblocking(False)
            self._verify_peer_uid = verify_peer_uid
            if on_shutdown is not None:
                self._on_shutdown = on_shutdown
            self._socket_path = path
            self._started_at = time.time()
            self.server = await asyncio.start_unix_server(
                self._handle,
                sock=sock,
                limit=16_384,
            )
        except BaseException:
            with contextlib.suppress(OSError):
                sock.close()
            if os.path.lexists(path):
                with contextlib.suppress(OSError):
                    st = os.lstat(path)
                    if not stat.S_ISLNK(st.st_mode) and stat.S_ISSOCK(st.st_mode):
                        path.unlink(missing_ok=True)
            self._socket_path = None
            raise

    async def close(self) -> None:
        self._closing = True
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
        tasks = list(self._connections)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        try:
            await self.service.close()
        finally:
            sock_path, self._socket_path = self._socket_path, None
            if sock_path is not None and os.path.lexists(sock_path):
                with contextlib.suppress(OSError):
                    st = os.lstat(sock_path)
                    if not stat.S_ISLNK(st.st_mode) and stat.S_ISSOCK(st.st_mode):
                        sock_path.unlink(missing_ok=True)

    async def serve_forever(self) -> None:
        if self.server is None:
            raise RuntimeError("HTTP service has not been started")
        try:
            await self.server.serve_forever()
        finally:
            await self.close()

    def _effective_idle_timeout(self) -> float:
        if self._idle_timeout_seconds is not None:
            return float(self._idle_timeout_seconds)
        daemon_cfg = getattr(self.service.config, "daemon", None)
        value = getattr(daemon_cfg, "idle_timeout_seconds", 1200.0)
        return float(value)

    async def _run_shutdown(self) -> None:
        callback = self._on_shutdown
        if callback is not None:
            await callback()
        else:
            await self.close()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        if self._closing or len(self._connections) >= 64:
            writer.close()
            return
        if self._verify_peer_uid:
            sock = writer.get_extra_info("socket")
            peer_uid = _peer_uid_from_socket(sock) if sock is not None else None
            if peer_uid is None or peer_uid != os.getuid():
                writer.close()
                with contextlib.suppress(Exception):
                    await writer.wait_closed()
                return
        self._connections.add(task)
        streaming = False
        trigger_shutdown = False
        try:
            async with asyncio.timeout(15):
                raw = await reader.readuntil(b"\r\n\r\n")
                lines = raw.decode("iso-8859-1").split("\r\n")
                method, target, version = lines[0].split(" ")
                if version != "HTTP/1.1" or not target.startswith("/"):
                    raise ServiceError("expected an HTTP/1.1 origin-form request")
                headers: dict[str, str] = {}
                for line in lines[1:-2]:
                    key, separator, value = line.partition(":")
                    key = key.lower()
                    if not separator or key in headers or key.strip() != key:
                        raise ServiceError("invalid or duplicate HTTP header")
                    headers[key] = value.strip()
                authorization = headers.get("authorization", "").encode("iso-8859-1")
                if not hmac.compare_digest(authorization, self._authorization):
                    raise ServiceError("authentication required", 401)
                if "origin" in headers:
                    raise ServiceError("browser-origin requests are not supported", 403)
                if "transfer-encoding" in headers:
                    raise ServiceError("chunked request bodies are not supported")
                length = int(headers.get("content-length", "0"))
                if not 0 <= length <= MAX_REQUEST_BYTES:
                    raise ServiceError("request body too large", 413)
                body = await reader.readexactly(length)
            parts = urlsplit(target)
            path = parts.path.rstrip("/").split("/")
            query = parse_qs(parts.query)
            data = json.loads(body) if body else {}
            if not isinstance(data, dict):
                raise ServiceError("request body must be a JSON object")
            if method == "GET" and len(path) == 5 and path[:3] == ["", "v1", "sessions"] and path[4] == "events":
                session = self.service.get(path[3])
                ui = session.ui
                cursor = query.get("after", [headers.get("last-event-id", "0")])[0]
                after = int(cursor)
                if not 0 <= after <= ui.sequence:
                    raise ServiceError("invalid event cursor")
                raw_client_id = query.get("client_id", [""])[0].strip()
                if len(raw_client_id) > 128:
                    raise ServiceError("client_id too long")
                client_id = raw_client_id or f"sse-{uuid.uuid4().hex[:12]}"
                session.attach_stream(client_id)
                self.service.touch_activity()
                try:
                    writer.write(
                        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                        b"Cache-Control: no-store\r\nConnection: close\r\n\r\n"
                    )
                    await writer.drain()
                    streaming = True
                    disconnected = asyncio.create_task(reader.read(1))
                    try:
                        iterator = ui.stream(after).__aiter__()
                        while not disconnected.done():
                            next_event = asyncio.ensure_future(anext(iterator))
                            try:
                                done, _pending = await asyncio.wait(
                                    {next_event, disconnected},
                                    return_when=asyncio.FIRST_COMPLETED,
                                )
                                if disconnected in done:
                                    break
                                event = next_event.result()
                                payload = json.dumps(
                                    event, ensure_ascii=True, separators=(",", ":")
                                )
                                writer.write(
                                    f"id: {event['sequence']}\ndata: {payload}\n\n".encode()
                                )
                                async with asyncio.timeout(15):
                                    await writer.drain()
                            except StopAsyncIteration:
                                break
                            finally:
                                if not next_event.done():
                                    next_event.cancel()
                                await asyncio.gather(next_event, return_exceptions=True)
                    finally:
                        disconnected.cancel()
                        await asyncio.gather(disconnected, return_exceptions=True)
                finally:
                    session.detach_stream(client_id)
                    self.service.touch_activity()
                return
            status, result = await self._route(method, path, query, data)
            if (
                status == 200
                and method == "POST"
                and path == ["", "v1", "daemon", "shutdown"]
                and not self._shutdown_requested
            ):
                self._shutdown_requested = True
                trigger_shutdown = True
            await self._respond(writer, status, result)
        except ServiceError as exc:
            if not streaming:
                await self._respond(writer, exc.status, {"error": safe_error_message(exc)})
        except PermissionError as exc:
            if not streaming:
                await self._respond(writer, 403, {"error": safe_error_message(exc)})
        except ConfigError as exc:
            if not streaming:
                await self._respond(writer, 400, {"error": safe_error_message(exc)})
        except (ValueError, UnicodeError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
            if not streaming:
                await self._respond(writer, 400, {"error": "invalid request"})
        except TimeoutError:
            if not streaming:
                await self._respond(writer, 408, {"error": "request timed out"})
        except (SessionError, OSError, RuntimeError) as exc:
            if not streaming:
                await self._respond(writer, 409, {"error": safe_error_message(exc)})
        except Exception:
            if not streaming:
                await self._respond(writer, 500, {"error": "internal service error"})
        finally:
            self._connections.discard(task)
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
            if trigger_shutdown:
                self._shutdown_task = asyncio.create_task(self._run_shutdown())

    @staticmethod
    def _prefix(path: list[str]) -> None:
        if path[:3] != ["", "v1", "sessions"]:
            raise ServiceError("endpoint not found", 404)

    async def _route_daemon(
        self,
        method: str,
        path: list[str],
        data: dict[str, Any],
    ) -> tuple[int, Any]:
        if len(path) == 4 and path[3] == "health" and method == "GET":
            return 200, {
                "status": "ok",
                "pid": os.getpid(),
                "version": __version__,
                "protocol_version": DAEMON_PROTOCOL_VERSION,
                "started_at": self._started_at,
                "idle_timeout_seconds": self._effective_idle_timeout(),
                **self.service.daemon_stats(),
            }
        if len(path) == 4 and path[3] == "shutdown" and method == "POST":
            force = _optional_bool(data, "force", False)
            stats = self.service.daemon_stats()
            if stats["active_turns"] > 0 and not force:
                raise ServiceError(
                    "cannot shut down daemon while turns are active; pass force=true to override",
                    409,
                )
            return 200, {"status": "shutting_down", "force": force}
        raise ServiceError("endpoint not found", 404)

    async def _route_queue_action(
        self, session: ServiceSession, data: dict[str, Any]
    ) -> tuple[int, Any]:
        action = _require_str(data, "action").strip().lower()
        host = session.host
        self.service.touch_activity()
        if action == "enqueue":
            text = _require_str(data, "text")
            if len(text) > 256_000:
                raise ServiceError("text exceeds maximum length")
            if len(host.steer_queue.items()) >= STEER_QUEUE_CAP:
                raise ServiceError("prompt queue is full", 409)
            raw_paths = data.get("attach_paths")
            attach_paths: list[Path] | None = None
            if raw_paths is not None:
                if not isinstance(raw_paths, list) or any(
                    not isinstance(p, str) for p in raw_paths
                ):
                    raise ServiceError("attach_paths must be a list of strings")
                attach_paths = [Path(p) for p in raw_paths]
            try:
                dropped = host.enqueue_steer(text, attach_paths=attach_paths)
            except TypeError:
                dropped = host.enqueue_steer(text)
            session.ui.publish("prompt_queued")
            await self.service.publish_state_sync(session)
            return 200, {"status": "enqueued", "dropped": bool(dropped)}
        if action == "remove":
            index = _require_int(data, "index")
            removed = bool(host.remove_queued_steer(index))
            await self.service.publish_state_sync(session)
            return 200, {"removed": removed}
        if action == "move":
            index = _require_int(data, "index")
            delta = _require_int(data, "delta")
            moved = bool(host.move_queued_steer(index, delta))
            await self.service.publish_state_sync(session)
            return 200, {"moved": moved}
        if action == "recall":
            opt_idx = _optional_int(data, "index")
            item = host.recall_queued_steer(opt_idx)
            await self.service.publish_state_sync(session)
            return 200, {
                "item": (
                    {
                        "text": item.text,
                        "attach_paths": [str(p) for p in item.attach_paths],
                        "sequence": item.sequence,
                    }
                    if item is not None
                    else None
                )
            }
        if action == "discard":
            host.discard_queued_input()
            await self.service.publish_state_sync(session)
            return 200, {"status": "discarded"}
        if action == "attach":
            raw_path = _require_str(data, "path")
            attached = host.attach_context_path(raw_path)
            await self.service.publish_state_sync(session)
            return 200, {"path": str(attached)}
        if action == "remove_attach":
            index = _require_int(data, "index")
            removed_path = host.remove_pending_attach(index)
            await self.service.publish_state_sync(session)
            return 200, {"removed": str(removed_path) if removed_path is not None else None}
        raise ServiceError(f"unknown queue action: {action}")

    async def _route_diff(
        self, session: ServiceSession, data: dict[str, Any]
    ) -> tuple[int, Any]:
        from noah_code.tools.git_tools import DiffFile

        action = _require_str(data, "action").strip().lower()
        host = session.host
        self.service.touch_activity()
        if action == "review":
            review = await host.diff_review()
            return 200, {"review": _serialize_diff_review(review)}
        if action == "review_file":
            rel_path = _require_str(data, "path")
            scope = _require_str(data, "scope")
            if scope not in {"staged", "unstaged"}:
                raise ServiceError("scope must be staged or unstaged")
            status_name = _optional_str(data, "status") or "modified"
            item = DiffFile(path=rel_path, scope=scope, status=status_name)
            await host.diff_review_file(item)
            return 200, {"file": _serialize_diff_file(item)}
        if action == "diagnostics":
            rel_path = _require_str(data, "path")
            scope = _optional_str(data, "scope") or "unstaged"
            status_name = _optional_str(data, "status") or "modified"
            item = DiffFile(path=rel_path, scope=scope, status=status_name)
            await host.diff_diagnostics(item)
            return 200, {"path": item.path, "diagnostics": item.diagnostics}
        if action == "document_symbols":
            rel_path = _require_str(data, "path")
            symbols = await host.agent.lsp.document_symbols(rel_path)
            return 200, {"path": rel_path, "symbols": str(symbols)}
        if action == "signature":
            rel_path = _require_str(data, "path")
            sig = await host.agent.git._review_signature(rel_path)
            return 200, {"path": rel_path, "signature": sig}
        if action == "path_error":
            rel_path = _require_str(data, "path")
            err = host.agent.git._review_path_error(rel_path)
            return 200, {"path": rel_path, "error": err}
        if action == "change_fingerprints":
            raw_fp = await host.agent.git.change_fingerprints()
            return 200, {
                "fingerprints": {
                    str(k): _json_safe_value(list(v)) for k, v in raw_fp.items()
                }
            }
        if action in {"revert_file", "stage_hunk", "revert_hunk"}:
            if session.active:
                raise ServiceError("session is busy", 409)
            rel_path = _require_str(data, "path")
            scope = _require_str(data, "scope")
            if scope not in {"staged", "unstaged"}:
                raise ServiceError("scope must be staged or unstaged")
            expected_revision = _optional_str(data, "expected_revision")
            if action == "revert_file":
                msg = await host.revert_diff_file(
                    rel_path, scope, expected_revision=expected_revision
                )
            else:
                hunk_patch = _require_str(data, "hunk_patch")
                if action == "stage_hunk":
                    msg = await host.stage_diff_hunk(
                        rel_path, scope, hunk_patch, expected_revision=expected_revision
                    )
                else:
                    msg = await host.revert_diff_hunk(
                        rel_path, scope, hunk_patch, expected_revision=expected_revision
                    )
            await self.service.publish_state_sync(session)
            return 200, {"status": "ok", "message": msg}
        raise ServiceError(f"unknown diff action: {action}")

    async def _route_undo(
        self, session: ServiceSession, data: dict[str, Any]
    ) -> tuple[int, Any]:
        action = _require_str(data, "action").strip().lower()
        if session.active:
            raise ServiceError("session is busy", 409)
        host = session.host
        self.service.touch_activity()
        async with session.lock:
            if action == "undo":
                use_checkpoint = _optional_bool(data, "use_checkpoint", False)
                rewind_conversation = _optional_bool(data, "rewind_conversation", False)
                before_sid = session.meta.session_id
                msg = await host.undo_last_turn_async(
                    use_checkpoint=use_checkpoint,
                    rewind_conversation=rewind_conversation,
                )
                after_meta = getattr(host, "meta", None)
                changed = False
                if after_meta is not None and after_meta.session_id != before_sid:
                    await self.service._rekey_session(before_sid, session, after_meta)
                    changed = True
                else:
                    await self.service.publish_state_sync(session)
                return 200, {
                    "status": "ok",
                    "message": msg,
                    "session_id": session.meta.session_id,
                    "session_changed": changed,
                }
            if action == "redo":
                msg = await host.redo_last_turn_async()
                await self.service.publish_state_sync(session)
                return 200, {"status": "ok", "message": msg}
            if action == "restore_checkpoint":
                target = data.get("ref")
                if target is None:
                    target = data.get("ref_or_seq")
                if target is None:
                    target = data.get("target")
                if not isinstance(target, (str, int)) or isinstance(target, bool) or (
                    isinstance(target, str) and not target.strip()
                ):
                    raise ServiceError("ref must be a non-empty string or integer")
                res = await host.restore_checkpoint_async(target)
                await self.service.publish_state_sync(session)
                payload = (
                    res.to_dict()
                    if hasattr(res, "to_dict")
                    else _json_safe_value(res)
                )
                return 200, {"status": "ok", "result": payload}
        raise ServiceError(f"unknown undo action: {action}")

    async def _route_work(
        self, session: ServiceSession, data: dict[str, Any]
    ) -> tuple[int, Any]:
        action = _require_str(data, "action").strip().lower()
        host = session.host
        self.service.touch_activity()
        if action == "snapshot":
            return 200, _json_safe_value(host.work_snapshot())
        if action == "logs":
            job_id = _require_str(data, "job_id")
            max_chars = _optional_int(data, "max_chars") or 8000
            if not 1 <= max_chars <= 64_000:
                raise ServiceError("max_chars must be between 1 and 64000")
            logs = host.work_job_logs(job_id, max_chars=max_chars)
            return 200, {"job_id": job_id, "logs": redact_secrets(str(logs))}
        if action == "stop":
            unit = _require_str(data, "unit").strip().lower()
            item_id = _optional_str(data, "item_id") or _optional_str(data, "id")
            if not item_id or not item_id.strip():
                raise ServiceError("item_id must be a non-empty string")
            msg = await host.stop_work_item(unit, item_id)
            await self.service.publish_state_sync(session)
            return 200, {"status": "ok", "message": str(msg)}
        if action == "diff":
            task_id = _optional_str(data, "task_id") or _optional_str(data, "id")
            if not task_id or not task_id.strip():
                raise ServiceError("task_id must be a non-empty string")
            diff_text = await host.work_agent_diff(task_id)
            return 200, {"task_id": task_id, "diff": redact_secrets(str(diff_text))}
        if action == "apply":
            if session.active:
                raise ServiceError("session is busy", 409)
            task_id = _optional_str(data, "task_id") or _optional_str(data, "id")
            if not task_id or not task_id.strip():
                raise ServiceError("task_id must be a non-empty string")
            msg = await host.apply_work_agent(task_id)
            await self.service.publish_state_sync(session)
            return 200, {"status": "ok", "message": str(msg)}
        if action == "cleanup":
            task_id = _optional_str(data, "task_id") or _optional_str(data, "id")
            if not task_id or not task_id.strip():
                raise ServiceError("task_id must be a non-empty string")
            msg = await host.cleanup_work_agent(task_id)
            await self.service.publish_state_sync(session)
            return 200, {"status": "ok", "message": str(msg)}
        if action == "follow_up":
            task_id = _optional_str(data, "task_id") or _optional_str(data, "id")
            if not task_id or not task_id.strip():
                raise ServiceError("task_id must be a non-empty string")
            prompt = _require_str(data, "prompt")
            msg = await host.follow_up_work_agent(task_id, prompt)
            await self.service.publish_state_sync(session)
            return 200, {"status": "ok", "message": str(msg)}
        raise ServiceError(f"unknown work action: {action}")

    async def _route_config(
        self, session: ServiceSession, data: dict[str, Any]
    ) -> tuple[int, Any]:
        action = _require_str(data, "action").strip().lower()
        host = session.host
        self.service.touch_activity()
        if action == "set_provider_api_key":
            provider = _require_str(data, "provider")
            api_key = _require_str(data, "api_key")
            try:
                res = await host.set_provider_api_key(provider, api_key)
            except KeyError as exc:
                raise ServiceError(str(exc), 404) from exc
            # Never echo api_key back to caller.
            return 200, {
                "status": "ok",
                "provider": str(getattr(res, "provider", provider)),
                "env_var": str(getattr(res, "env_var", "")),
                "persisted": bool(getattr(res, "persisted", True)),
                "message": str(getattr(res, "message", "API key saved")),
            }

        if session.active:
            raise ServiceError("session is busy", 409)
        async with session.lock:
            if action == "configure_provider":
                provider = _require_str(data, "provider")
                model = _require_str(data, "model")
                try:
                    msg = await host.configure_provider(
                        provider,
                        model,
                        alias=_optional_str(data, "alias"),
                        base_url=_optional_str(data, "base_url"),
                        api_key_env=_optional_str(data, "api_key_env"),
                        client_type=_optional_str(data, "client_type") or "completion",
                        reasoning_effort=_optional_str(data, "reasoning_effort"),
                    )
                except KeyError as exc:
                    raise ServiceError(str(exc), 404) from exc
                if getattr(host, "meta", None) is not None:
                    session.meta = host.meta
                await self.service.publish_state_sync(session)
                return 200, {"status": "ok", "message": str(msg), "meta": _summary(session.meta)}
            if action == "configure_permission_mode":
                mode = _require_str(data, "mode")
                msg = await host.configure_permission_mode(mode)
                await self.service.publish_state_sync(session)
                return 200, {"status": "ok", "message": str(msg)}
            if action == "cycle_reasoning":
                reverse = _optional_bool(data, "reverse", False)
                res = await host.cycle_reasoning_effort_async(reverse=reverse)
                if getattr(host, "meta", None) is not None:
                    session.meta = host.meta
                await self.service.publish_state_sync(session)
                return 200, {
                    "status": "ok",
                    "effort": str(getattr(res, "effort", session.meta.reasoning_effort)),
                    "toast": str(getattr(res, "toast", "")),
                }
            if action == "switch_model":
                model = _require_str(data, "model").strip()
                if any(ch.isspace() for ch in model):
                    raise ServiceError("model must not contain whitespace")
                effort = _optional_str(data, "reasoning_effort")
                if effort is not None and effort not in REASONING_EFFORTS:
                    raise ServiceError(
                        "reasoning_effort must be one of: " + ", ".join(REASONING_EFFORTS)
                    )
                save_global = _optional_bool(data, "save_global", False)
                switch_fn = getattr(host, "_switch_model", None)
                if callable(switch_fn) and getattr(host, "_agent", None) is not None:
                    await switch_fn(model, reasoning_effort=effort)
                else:
                    session.meta.model = model
                    if effort is not None:
                        session.meta.reasoning_effort = effort
                    if getattr(host, "meta", None) is not None:
                        host.meta.model = model
                        if effort is not None:
                            host.meta.reasoning_effort = effort
                    if hasattr(host, "config"):
                        host.config.model = model
                        if effort is not None:
                            host.config.reasoning_effort = effort
                    await asyncio.to_thread(self.service.store.save_meta, session.meta)
                if save_global:
                    from noah_code.config import save_user_default_model, save_user_reasoning_effort

                    await asyncio.to_thread(save_user_default_model, model)
                    if effort is not None:
                        await asyncio.to_thread(save_user_reasoning_effort, effort)
                    if hasattr(host, "config"):
                        host.config.model = model
                        if effort is not None:
                            host.config.reasoning_effort = effort
                if getattr(host, "meta", None) is not None:
                    session.meta = host.meta
                await self.service.publish_state_sync(session)
                return 200, {
                    "status": "ok",
                    "model": session.meta.model,
                    "reasoning_effort": session.meta.reasoning_effort,
                }
            if action == "set_mode":
                mode = _require_str(data, "mode").strip().lower()
                if mode not in {"build", "plan"}:
                    raise ServiceError("mode must be 'build' or 'plan'")
                upgrade_lease = getattr(host, "_ensure_mode_lease", None)
                if callable(upgrade_lease):
                    await upgrade_lease(mode)
                if getattr(host, "_agent", None) is not None:
                    host.agent.set_mode(mode)
                session.meta.mode = mode
                if getattr(host, "meta", None) is not None:
                    host.meta.mode = mode
                if hasattr(host, "config"):
                    host.config.mode = mode
                await asyncio.to_thread(self.service.store.save_meta, session.meta)
                status_fn = getattr(host, "status_prompt", None)
                if callable(status_fn):
                    session.ui.set_status(status_fn())
                await self.service.publish_state_sync(session)
                return 200, {"status": "ok", "mode": mode}
        raise ServiceError(f"unknown config action: {action}")

    async def _route_mcp(
        self, session: ServiceSession, data: dict[str, Any]
    ) -> tuple[int, Any]:
        action = _require_str(data, "action").strip().lower()
        host = session.host
        self.service.touch_activity()
        try:
            if action == "list":
                list_fn = getattr(host, "list_mcp_infos", None)
                presets_fn = getattr(host, "list_mcp_presets", None)
                import_fn = getattr(host, "list_importable_mcp_servers", None)
                health_fn = getattr(host, "mcp_server_health", None)
                servers = (
                    [_serialize_mcp_info(r) for r in await asyncio.to_thread(list_fn)]
                    if callable(list_fn)
                    else []
                )
                presets = (
                    [_serialize_mcp_preset(p) for p in presets_fn()]
                    if callable(presets_fn)
                    else []
                )
                importable_raw = (
                    await asyncio.to_thread(import_fn) if callable(import_fn) else []
                )
                # Never leak env/headers from external MCP configs over HTTP.
                importable = [
                    {"name": str(name), "source": str(src)}
                    for name, _spec, src in importable_raw
                ]
                health = _json_safe_value(health_fn()) if callable(health_fn) else {}
                return 200, {
                    "servers": servers,
                    "presets": presets,
                    "importable": importable,
                    "attached": sorted(str(x) for x in getattr(host, "_mcp_attached", ())),
                    "errors": {
                        str(k): _redact_bounded_string(str(v), 500)
                        for k, v in (getattr(host, "_mcp_errors", {}) or {}).items()
                    },
                    "health": health,
                }
            if action == "health":
                health_fn = getattr(host, "mcp_server_health", None)
                return 200, {
                    "health": _json_safe_value(health_fn()) if callable(health_fn) else {},
                    "attached": sorted(str(x) for x in getattr(host, "_mcp_attached", ())),
                    "errors": {
                        str(k): _redact_bounded_string(str(v), 500)
                        for k, v in (getattr(host, "_mcp_errors", {}) or {}).items()
                    },
                }
            if action == "connect":
                name = _require_str(data, "name")
                msg = await host.connect_mcp_server(name)
                await self.service.publish_state_sync(session)
                return 200, {"status": "ok", "message": str(msg)}
            if action == "add":
                kind = _require_str(data, "kind")
                name = _require_str(data, "name")
                target = _require_str(data, "target")
                msg = await host.add_mcp_server(kind, name, target)
                await self.service.publish_state_sync(session)
                return 200, {"status": "ok", "message": str(msg)}
            if action == "preset":
                preset_key = (
                    _optional_str(data, "preset_key")
                    or _optional_str(data, "key")
                    or _optional_str(data, "name")
                )
                if not preset_key or not preset_key.strip():
                    raise ServiceError("preset_key must be a non-empty string")
                env_value = _optional_str(data, "env_value")
                msg = await host.connect_mcp_preset(preset_key, env_value=env_value)
                await self.service.publish_state_sync(session)
                return 200, {"status": "ok", "message": str(msg)}
            if action == "import":
                raw_names = data.get("names")
                names: list[str] | None = None
                if raw_names is not None:
                    if not isinstance(raw_names, list) or any(
                        not isinstance(item, str) for item in raw_names
                    ):
                        raise ServiceError("names must be a list of strings")
                    names = list(raw_names)
                msg = await host.import_external_mcp_servers(names)
                await self.service.publish_state_sync(session)
                return 200, {"status": "ok", "message": str(msg)}
            if action == "remove":
                name = _require_str(data, "name")
                msg = await host.remove_mcp_server(name)
                await self.service.publish_state_sync(session)
                return 200, {"status": "ok", "message": str(msg)}
        except KeyError as exc:
            raise ServiceError(str(exc), 404) from exc
        raise ServiceError(f"unknown mcp action: {action}")

    async def _route_skills(
        self, session: ServiceSession, data: dict[str, Any]
    ) -> tuple[int, Any]:
        action = _require_str(data, "action").strip().lower()
        host = session.host
        self.service.touch_activity()
        if action == "list":
            list_fn = getattr(host, "list_skill_infos", None)
            skills = [_json_safe_value(item) for item in list_fn()] if callable(list_fn) else []
            return 200, {"skills": skills}
        if action == "diagnostics":
            diag_fn = getattr(host, "skill_diagnostics", None)
            diag = (
                _json_safe_value(diag_fn())
                if callable(diag_fn)
                else {
                    "conflicts": [],
                    "notices": [],
                    "conflict_count": 0,
                    "notice_count": 0,
                    "has_issues": False,
                }
            )
            return 200, {"diagnostics": diag}
        if action == "add":
            raw_path = _require_str(data, "path")
            info = await asyncio.to_thread(host.add_skill_from_path, raw_path)
            await self.service.publish_state_sync(session)
            return 200, {"status": "ok", "skill": _json_safe_value(info)}
        raise ServiceError(f"unknown skills action: {action}")

    async def _route(
        self,
        method: str,
        path: list[str],
        query: dict[str, list[str]],
        data: dict[str, Any],
    ) -> tuple[int, Any]:
        if path[:3] == ["", "v1", "daemon"]:
            return await self._route_daemon(method, path, data)
        self._prefix(path)
        if len(path) == 3:
            if method == "GET":
                cwd = query.get("cwd", [None])[0]
                recent_raw = query.get("recent", ["false"])[0].strip().lower()
                recent = recent_raw in {"1", "true", "yes", "on"}
                limit = int(query["limit"][0]) if "limit" in query else None
                if limit is not None and not 1 <= limit <= 200:
                    raise ServiceError("limit must be between 1 and 200")
                sessions = await self.service.list_sessions(
                    cwd=cwd, recent=recent, limit=limit
                )
                return 200, {"sessions": sessions}
            if method == "POST":
                for key in ("cwd", "session_id", "client_id"):
                    if key in data and data[key] is not None and not isinstance(data[key], str):
                        raise ServiceError(f"{key} must be a string")
                for key in ("continue_session", "reattach_workspace", "reuse_idle", "force_new"):
                    if key in data and data[key] is not None and not isinstance(data[key], bool):
                        raise ServiceError(f"{key} must be a boolean")
                overrides = data.get("overrides")
                if overrides is not None and not isinstance(overrides, dict):
                    raise ServiceError("overrides must be an object")
                mcp_servers = data.get("mcp_servers")
                if mcp_servers is None and "mcpServers" in data:
                    mcp_servers = data.get("mcpServers")
                if mcp_servers is not None and not isinstance(mcp_servers, dict):
                    raise ServiceError("mcp_servers must be an object")
                session, reattached = await self.service.open_or_attach_session(
                    cwd=data.get("cwd"),
                    session_id=data.get("session_id"),
                    continue_session=bool(data.get("continue_session", False)),
                    reattach_workspace=bool(data.get("reattach_workspace", False)),
                    reuse_idle=bool(data.get("reuse_idle", False)),
                    force_new=bool(data.get("force_new", False)),
                    overrides=overrides,
                    mcp_servers=mcp_servers,
                    client_id=data.get("client_id"),
                )
                payload = {**session.snapshot(), "reattached": reattached}
                return (200 if reattached else 201), payload
        if len(path) >= 4:
            session_id = path[3]
            session = self.service.get(session_id)
            if len(path) == 4:
                if method == "GET":
                    return 200, session.snapshot()
                if method == "DELETE":
                    await self.service.close_session(session_id)
                    return 200, {"status": "closed"}
            if len(path) == 5:
                action = path[4]
                if method == "POST" and action == "prompt":
                    if not isinstance(data.get("queue", False), bool):
                        raise ServiceError("queue must be a boolean")
                    return 202, self.service.submit(
                        session_id, data.get("prompt", ""), queue=data.get("queue", False)
                    )
                if method == "POST" and action == "command":
                    line = _require_str(data, "line")
                    queue = _optional_bool(data, "queue", False)
                    return await self.service.execute_command(session_id, line, queue=queue)
                if method == "POST" and action == "cancel":
                    req_id = data.get("request_id")
                    if req_id is not None and not isinstance(req_id, str):
                        raise ServiceError("request_id must be a string")
                    cancelled = await self.service.cancel(session_id, request_id=req_id)
                    return 200, {"status": "cancelled" if cancelled else "ignored"}
                if method == "POST" and action == "recover":
                    return 202, self.service.recover(session_id)
                if method == "POST" and action == "detach":
                    client_id = _optional_str(data, "client_id") or ""
                    if client_id:
                        session.detach_client(client_id)
                    self.service.touch_activity()
                    return 200, {
                        "status": "detached",
                        "session_id": session.meta.session_id,
                        "attached_clients": len(session.attached_clients),
                    }
                if method == "POST" and action == "switch":
                    if session.active:
                        raise ServiceError("session is busy", 409)
                    self.service.touch_activity()
                    async with session.lock:
                        before_sid = session.meta.session_id
                        start_new = _optional_bool(data, "new", False)
                        target_sid = _optional_str(data, "session_id")
                        if start_new:
                            ws_path = _optional_str(data, "workspace_path")
                            wt_name = _optional_str(data, "worktree_name") or ""
                            target_ws = open_workspace(ws_path) if ws_path else None
                            if target_ws is not None and self.service.restrict_workspace and (
                                not target_ws.root.resolve().is_relative_to(
                                    self.service.workspace.root.resolve()
                                )
                            ):
                                raise ServiceError(
                                    "workspace outside service root is not allowed", 403
                                )
                            if target_ws is not None and any(
                                other is not session
                                and not other.closed
                                and other.host.workspace.root == target_ws.root
                                for other in self.service.sessions.values()
                            ):
                                raise ServiceError(
                                    "workspace already active; close it or use a separate worktree",
                                    409,
                                )
                            new_meta = await session.host.start_new_session(
                                workspace=target_ws, worktree_name=wt_name
                            )
                        elif target_sid:
                            await self.service.verify_restricted_session(target_sid)
                            if (
                                target_sid in self.service.sessions
                                and target_sid != before_sid
                            ):
                                raise ServiceError(
                                    "target session is already open; attach to it directly",
                                    409,
                                )
                            new_meta = await session.host.switch_session(target_sid)
                        else:
                            raise ServiceError("switch requires session_id or new=true")
                        await self.service._rekey_session(before_sid, session, new_meta)
                        return 200, {**session.snapshot(), "previous_session_id": before_sid}
                if method == "POST" and action == "rename":
                    title = _require_str(data, "title")
                    target_sid = _optional_str(data, "session_id") or session_id
                    if target_sid != session_id:
                        await self.service.verify_restricted_session(target_sid)
                    self.service.touch_activity()
                    rename_fn = getattr(session.host, "rename_session", None)
                    if callable(rename_fn):
                        renamed = await rename_fn(target_sid, title)
                    else:
                        renamed = await asyncio.to_thread(
                            self.service.store.rename, target_sid, title
                        )
                    if target_sid == session.meta.session_id:
                        session.meta.title = renamed.title
                        session.meta.updated_at = renamed.updated_at
                        await self.service.publish_state_sync(session)
                    return 200, _summary(renamed)
                if method == "POST" and action == "fork":
                    if session.active:
                        raise ServiceError("session is busy", 409)
                    self.service.touch_activity()
                    async with session.lock:
                        before_sid = session.meta.session_id
                        target_sid = _optional_str(data, "session_id") or before_sid
                        if target_sid != before_sid:
                            await self.service.verify_restricted_session(target_sid)
                        turn = _optional_int(data, "turn")
                        before_order = _optional_int(data, "before_event_order")
                        up_to_order = _optional_int(data, "up_to_event_order")
                        fork_title = _optional_str(data, "title")
                        fork_at_fn = getattr(session.host, "fork_session_at", None)
                        if callable(fork_at_fn):
                            forked = await fork_at_fn(
                                target_sid,
                                turn=turn,
                                before_event_order=before_order,
                                up_to_event_order=up_to_order,
                                title=fork_title,
                            )
                        else:
                            forked = await session.host.fork_session(target_sid)
                        await self.service._rekey_session(before_sid, session, forked)
                        return 200, {**session.snapshot(), "previous_session_id": before_sid}
                if method == "POST" and action == "export":
                    fmt = _optional_str(data, "format") or _optional_str(data, "fmt") or "md"
                    output_path = _optional_str(data, "output_path")
                    target_sid = _optional_str(data, "session_id") or session_id
                    if target_sid != session_id:
                        await self.service.verify_restricted_session(target_sid)
                    if output_path and output_path.strip() and self.service.restrict_workspace:
                        raw_target = Path(output_path.strip()).expanduser()
                        resolved_target = (
                            raw_target.resolve()
                            if raw_target.is_absolute()
                            else (session.host.workspace.root / raw_target).resolve()
                        )
                        if not resolved_target.is_relative_to(
                            self.service.workspace.root.resolve()
                        ):
                            raise ServiceError(
                                "export path outside service root is not allowed", 403
                            )
                    self.service.touch_activity()
                    content, written = await session.host.export_session(
                        fmt, output_path, session_id=target_sid
                    )
                    return 200, {
                        "format": fmt,
                        "content": content,
                        "output_path": str(written) if written is not None else None,
                    }
                if method == "POST" and action == "worktree":
                    wt_action = (_optional_str(data, "action") or "list").strip().lower()
                    self.service.touch_activity()
                    if wt_action == "list":
                        rows = await asyncio.to_thread(session.host.worktree_manager().list)
                        return 200, {
                            "worktrees": [
                                {
                                    "name": item.name,
                                    "branch": item.branch,
                                    "directory": str(item.directory),
                                }
                                for item in rows
                            ]
                        }
                    if wt_action == "create":
                        if session.active:
                            raise ServiceError("session is busy", 409)
                        name = _optional_str(data, "name")
                        include_dirty = _optional_bool(data, "include_dirty", False)
                        async with session.lock:
                            before_sid = session.meta.session_id
                            new_meta = await session.host.create_worktree_session(
                                name, include_dirty=include_dirty
                            )
                            await self.service._rekey_session(before_sid, session, new_meta)
                            return 200, {
                                **session.snapshot(),
                                "previous_session_id": before_sid,
                            }
                    if wt_action == "remove":
                        name = _require_str(data, "name")
                        removed = await asyncio.to_thread(session.host.remove_worktree, name)
                        return 200, {
                            "status": "removed",
                            "name": removed.name,
                            "directory": str(removed.directory),
                        }
                    raise ServiceError(f"unknown worktree action: {wt_action}")
                if method == "GET" and action == "state":
                    return 200, await self.service.build_state(session)
                if method == "GET" and action == "history":
                    before = int(query["before"][0]) if "before" in query else None
                    limit = int(query.get("limit", ["50"])[0])
                    fmt = query.get("format", [""])[0].strip().lower()
                    if fmt not in {"", "projected", "raw"}:
                        raise ServiceError("format must be 'projected' or 'raw'")
                    rows = await session.host.load_history_page(before=before, limit=limit)
                    if fmt == "raw":
                        events = [_history_event_raw(row) for row in rows]
                    else:
                        events = [
                            item for row in rows if (item := _history_event(row)) is not None
                        ]
                    return 200, {
                        "events": events,
                        "before": rows[0].insertion_order if rows else None,
                    }
                if method == "POST" and action == "diff":
                    return await self._route_diff(session, data)
                if method == "POST" and action == "undo":
                    return await self._route_undo(session, data)
                if method == "POST" and action == "work":
                    return await self._route_work(session, data)
                if method == "POST" and action == "config":
                    return await self._route_config(session, data)
                if method == "POST" and action == "mcp":
                    return await self._route_mcp(session, data)
                if method == "POST" and action == "skills":
                    return await self._route_skills(session, data)
            if len(path) == 6 and path[4] == "queue" and path[5] == "resume" and method == "POST":
                resumed = self.service.resume_queue(session_id)
                return (202 if resumed["status"] == "running" else 200), resumed
            if len(path) == 6 and path[4] == "queue" and path[5] == "action" and method == "POST":
                return await self._route_queue_action(session, data)
            if len(path) == 6 and path[4] == "interactions" and method == "POST":
                self.service.touch_activity()
                session.ui.answer(path[5], data)
                return 200, {"status": "answered"}
        raise ServiceError("endpoint not found", 404)

    @staticmethod
    async def _respond(writer: asyncio.StreamWriter, status: int, value: Any) -> None:
        body = json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode()
        reason = {
            200: "OK",
            201: "Created",
            202: "Accepted",
            400: "Bad Request",
            401: "Unauthorized",
            403: "Forbidden",
            404: "Not Found",
            408: "Request Timeout",
            409: "Conflict",
            413: "Payload Too Large",
            500: "Internal Server Error",
            503: "Service Unavailable",
        }.get(status, "Error")
        writer.write(
            f"HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\nCache-Control: no-store\r\n"
            "Connection: close\r\n\r\n".encode()
            + body
        )
        with contextlib.suppress(ConnectionError, TimeoutError):
            async with asyncio.timeout(15):
                await writer.drain()


async def serve_http(
    service: AgentService,
    *,
    token: str,
    host: str = "127.0.0.1",
    port: int = 0,
) -> HTTPService:
    """Start an HTTP endpoint; caller owns serve_forever()/close()."""
    return await HTTPService(service, token).start(host, port)


async def serve_unix(
    service: AgentService,
    socket_path: Path,
    *,
    auth_token: str,
    verify_peer_uid: bool = True,
    on_shutdown: Callable[[], Awaitable[None]] | None = None,
    idle_timeout_seconds: float | None = None,
) -> HTTPService:
    """Start an authenticated AF_UNIX HTTP/SSE endpoint with peer-UID verification."""

    endpoint = HTTPService(
        service,
        auth_token,
        verify_peer_uid=verify_peer_uid,
        on_shutdown=on_shutdown,
        idle_timeout_seconds=idle_timeout_seconds,
    )
    await endpoint.start_unix(
        socket_path,
        verify_peer_uid=verify_peer_uid,
        on_shutdown=on_shutdown,
    )
    return endpoint
