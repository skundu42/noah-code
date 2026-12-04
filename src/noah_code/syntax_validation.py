"""Three-tier zero-false-positive pre-write syntax validation.

All validators operate purely on postimage bytes without executing user code:

- Tier 1 (<2ms): Exact in-process grammar parsers for Python, strict JSON,
  JSONC, TOML, YAML (via ``yaml.compose_all`` + ``CSafeLoader``), and XML/SVG/
  MSBuild/Plist.
- Tier 2 (5-25ms, timeout 0.5s): Pure-parse stdin-only subprocess validators
  for Shell (``bash/zsh/sh -n``), Go (``gofmt -e``), Ruby (``ruby -c -``), and
  PHP (``php -n -l``). Zero temp files; fail-open if missing, timed out, or
  the existing file already fails the same parser.
- Tier 3 (<2ms): Language-aware lexical structural validator checking only
  ``()``, ``[]``, ``{}`` balance (never ``<>``), unclosed string literals, and
  unclosed ``/*`` block comments, with fail-open when ``before`` already fails.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from noah_code.credentials import scrubbed_subprocess_env

_MAX_XML_BYTES = 2 * 1024 * 1024
_MAX_YAML_BYTES = 2 * 1024 * 1024
_MAX_TIER2_BYTES = 512 * 1024
_MAX_TIER3_BYTES = 512 * 1024
_SUBPROCESS_TIMEOUT_SECONDS = 0.5

_XML_EXTENSIONS = frozenset(
    {
        ".xml",
        ".svg",
        ".csproj",
        ".fsproj",
        ".vbproj",
        ".props",
        ".targets",
        ".plist",
        ".xhtml",
    }
)
_SHELL_EXTENSIONS = frozenset({".sh", ".bash", ".zsh"})
_JS_TS_LEX_EXTENSIONS = frozenset({".ts", ".mts", ".cts", ".mjs", ".cjs"})
_C_CPP_EXTENSIONS = frozenset({".c", ".h", ".cc", ".cpp", ".cxx", ".hh", ".hpp", ".hxx"})
_CSS_EXTENSIONS = frozenset({".css", ".scss", ".less"})

_JS_REGEX_PRECEDING_KEYWORDS = frozenset(
    {
        "return",
        "case",
        "throw",
        "delete",
        "void",
        "typeof",
        "yield",
        "await",
        "in",
        "instanceof",
        "of",
        "new",
        "else",
        "do",
        "export",
        "default",
        "extends",
        "as",
        "satisfies",
    }
)
_JS_CONTROL_PAREN_KEYWORDS = frozenset({"if", "while", "for", "with"})
_SWIFT_REGEX_PRECEDING_KEYWORDS = frozenset(
    {
        "return",
        "case",
        "throw",
        "where",
        "in",
        "try",
        "await",
        "as",
        "is",
        "else",
        "do",
        "yield",
        "repeat",
    }
)
_CLOSE_TO_OPEN = {")": "(", "]": "[", "}": "{"}
_OPEN_TO_CLOSE = {"(": ")", "[": "]", "{": "}"}
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")

_RE_TOML_LOC = re.compile(r"at line (\d+), column (\d+)")
_RE_GOFMT_ERR = re.compile(r"^<standard input>:(\d+):(\d+):\s*(.+)$")
_RE_SHELL_LINE_ERR = re.compile(r"^[^:\n]+:\s*(?:line\s+)?(\d+):\s*(.+)$")
_RE_SHELL_PLAIN_ERR = re.compile(r"^[^:\n]+:\s*(.+)$")
_RE_RUBY_ERR = re.compile(r"^-:(\d+):\s*(.+)$")
_RE_PHP_ERR = re.compile(
    r"(?:PHP\s+)?(?:Parse|Fatal)\s+error:\s*(.+?)\s+in\s+.+?\s+on\s+line\s+(\d+)",
    re.IGNORECASE,
)
_RE_C_CONDITIONAL_PP = re.compile(r"(?m)^[ \t]*#[ \t]*(?:if|ifdef|ifndef|else|elif)\b")
_RE_SWIFT_CONDITIONAL_PP = re.compile(r"(?m)^[ \t]*#(?:if|elseif|else)\b")
_RE_CSHARP_CONDITIONAL_PP = re.compile(r"(?m)^[ \t]*#[ \t]*(?:if|elif|else)\b")
_RE_JS_JSX_REACT_IMPORT = re.compile(
    r"""(?m)(?:@jsx\b|\bfrom\s+["'](?:react|preact|solid-js)(?:/[^"']*)?["'])"""
)
_RE_JS_JSX_TAG = re.compile(
    r"""(?:<>|</>|<[A-Za-z][A-Za-z0-9$.-]*(?:\s+[A-Za-z_$][\w$-]*\s*=|\s*/>)|</[A-Za-z][A-Za-z0-9$.-]*\s*>|(?:return|=>|=)\s*\(?\s*<[A-Za-z][A-Za-z0-9$.-]*(?:\s|>|/>))"""
)
_RE_QUOTED_SINGLE_LINE = re.compile(
    r'"(?:\\.|[^"\\\r\n])*"|\'(?:\\.|[^\'\\\r\n])*\'|`(?:\\.|[^`\\\r\n])*`'
)
_RE_LINE_COMMENT = re.compile(r"//[^\r\n]*")


@dataclass(frozen=True)
class _LexFailure:
    message: str
    lineno: int
    column: int


def _load_before(resolved: Path, before: bytes | None) -> bytes | None:
    if before is not None:
        return before
    if resolved.is_file():
        with contextlib.suppress(OSError):
            return resolved.read_bytes()
    return None


def _format_caret_context(
    text: str | None,
    lineno: int | None,
    column: int | None,
    *,
    line_text: str | None = None,
) -> str:
    if line_text is None:
        if text is None or lineno is None or lineno < 1:
            return ""
        lines = text.splitlines()
        if lineno > len(lines):
            return ""
        line_text = lines[lineno - 1]
    cleaned = line_text.rstrip("\r\n")
    if not cleaned:
        return ""
    col = max(1, column or 1)
    left = max(0, col - 81)
    excerpt = cleaned[left : left + 200]
    caret = " " * min(200, max(0, col - left - 1)) + "^"
    return f"\n{excerpt}\n{caret}" if excerpt else ""


def _format_validation_error(
    language: str,
    display: str,
    message: str,
    *,
    lineno: int | None = None,
    column: int | None = None,
    text: str | None = None,
    line_text: str | None = None,
    extra: str = "",
) -> str:
    loc_suffix = f":{lineno}:{max(1, column or 1)}" if lineno is not None else ""
    context = _format_caret_context(text, lineno, column, line_text=line_text)
    return (
        f"{language} syntax validation failed: {display}{loc_suffix}: "
        f"{message}. No files changed.{context}{extra}"
    )


def validate_source_postimage(
    resolved: Path,
    data: bytes,
    *,
    display: str | None = None,
    before: bytes | None = None,
) -> None:
    """Validate source postimage bytes before writing; raise ``ValueError`` on syntax errors."""
    rel = display if display is not None else str(resolved)
    suffix = resolved.suffix.lower()

    # Tier 1: Exact in-process grammar parsers.
    if suffix in {".py", ".pyi"}:
        _validate_python(resolved, data, rel, before=before)
        return
    if suffix == ".jsonc" or (suffix == ".json" and _is_known_jsonc_path(resolved)):
        _validate_jsonc(data, rel)
        return
    if suffix == ".json":
        _validate_json(resolved, data, rel, before=before)
        return
    if suffix == ".toml":
        _validate_toml(data, rel)
        return
    if suffix in {".yaml", ".yml"}:
        _validate_yaml(resolved, data, rel)
        return
    if suffix in _XML_EXTENSIONS:
        _validate_xml(data, rel)
        return

    # Tier 2: Pure-parse stdin subprocess validators (fail-open if missing/timed out).
    if suffix in _SHELL_EXTENSIONS:
        _validate_shell(resolved, data, rel, before=before)
        return
    if suffix == ".go":
        if not _validate_go_subprocess(resolved, data, rel, before=before):
            _validate_tier3(resolved, data, rel, mode="go", language="Go", before=before)
        return
    if suffix == ".rb":
        _validate_ruby(resolved, data, rel, before=before)
        return
    if suffix == ".php":
        _validate_php(resolved, data, rel, before=before)
        return

    # Tier 3: Fast language-aware lexical structural validator.
    if suffix in {".jsx", ".tsx"}:
        return
    if suffix in _JS_TS_LEX_EXTENSIONS:
        lang = "TypeScript" if suffix in {".ts", ".mts", ".cts"} else "JavaScript"
        _validate_tier3(resolved, data, rel, mode="js", language=lang, before=before)
        return
    if suffix == ".js":
        _validate_tier3(resolved, data, rel, mode="js_maybe_jsx", language="JavaScript", before=before)
        return
    if suffix == ".rs":
        _validate_tier3(resolved, data, rel, mode="rust", language="Rust", before=before)
        return
    if suffix in _C_CPP_EXTENSIONS:
        lang = "C" if suffix in {".c", ".h"} else "C++"
        _validate_tier3(resolved, data, rel, mode="cpp", language=lang, before=before)
        return
    if suffix == ".java":
        _validate_tier3(resolved, data, rel, mode="java", language="Java", before=before)
        return
    if suffix in {".kt", ".kts"}:
        _validate_tier3(resolved, data, rel, mode="kotlin", language="Kotlin", before=before)
        return
    if suffix == ".swift":
        _validate_tier3(resolved, data, rel, mode="swift", language="Swift", before=before)
        return
    if suffix == ".cs":
        _validate_tier3(resolved, data, rel, mode="csharp", language="C#", before=before)
        return
    if suffix == ".zig":
        _validate_tier3(resolved, data, rel, mode="zig", language="Zig", before=before)
        return
    if suffix in _CSS_EXTENSIONS:
        mode = suffix.lstrip(".")
        lang = {".css": "CSS", ".scss": "SCSS", ".less": "LESS"}[suffix]
        _validate_tier3(resolved, data, rel, mode=mode, language=lang, before=before)


# ---------------------------------------------------------------------------
# Tier 1 — Exact in-process grammar parsers
# ---------------------------------------------------------------------------


def _validate_python(
    resolved: Path, data: bytes, display: str, *, before: bytes | None = None
) -> None:
    """Compile Python postimages in memory; never import or execute user code."""
    try:
        compile(data, str(resolved), "exec", dont_inherit=True)
    except SyntaxError as exc:
        prev = _load_before(resolved, before)
        already_invalid = False
        if prev is not None:
            try:
                compile(prev, str(resolved), "exec", dont_inherit=True)
            except (SyntaxError, ValueError):
                already_invalid = True
        line = (exc.text or "").rstrip("\r\n")
        column = max(1, exc.offset or 1)
        guidance = (
            "The existing file also has a syntax error. Submit a complete repair "
            "that leaves the whole file valid, using one write or atomic patch."
            if already_invalid
            else "Re-read the edit anchor and check the complete replacement, including indentation."
        )
        extra = (
            f"\n{guidance} "
            f"Validation uses Python {sys.version_info.major}.{sys.version_info.minor}."
        )
        raise ValueError(
            _format_validation_error(
                "Python",
                display,
                exc.msg,
                lineno=exc.lineno or 1,
                column=column,
                line_text=line,
                extra=extra,
            )
        ) from exc


def _is_known_jsonc_path(resolved: Path) -> bool:
    name = resolved.name.lower()
    if name in {"tsconfig.json", "jsconfig.json"}:
        return True
    if (name.startswith("tsconfig.") or name.startswith("jsconfig.")) and name.endswith(".json"):
        return True
    lower_parts = {part.lower() for part in resolved.parts}
    if ".vscode" in lower_parts:
        return True
    return name == "devcontainer.json" and ".devcontainer" in lower_parts


def _strip_jsonc(text: str) -> str:
    """Strip JSONC comments and trailing commas while preserving exact line/col offsets."""
    n = len(text)
    out: list[str] = []
    i = 0
    line = 1
    col = 1

    # Pass 1: strip // and /* */ comments outside "..." strings, keeping \r and \n verbatim.
    while i < n:
        ch = text[i]
        if ch == '"':
            out.append(ch)
            i += 1
            col += 1
            while i < n:
                sc = text[i]
                out.append(sc)
                i += 1
                if sc == "\n":
                    line += 1
                    col = 1
                else:
                    col += 1
                if sc == "\\":
                    if i < n:
                        esc = text[i]
                        out.append(esc)
                        i += 1
                        if esc == "\n":
                            line += 1
                            col = 1
                        else:
                            col += 1
                elif sc == '"':
                    break
            continue

        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            out.append(" ")
            out.append(" ")
            i += 2
            col += 2
            while i < n and text[i] not in ("\n", "\r"):
                out.append(" ")
                i += 1
                col += 1
            continue

        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            start_line, start_col = line, col
            out.append(" ")
            out.append(" ")
            i += 2
            col += 2
            closed = False
            while i < n:
                bc = text[i]
                if bc == "*" and i + 1 < n and text[i + 1] == "/":
                    out.append(" ")
                    out.append(" ")
                    i += 2
                    col += 2
                    closed = True
                    break
                if bc in ("\n", "\r"):
                    out.append(bc)
                    if bc == "\n":
                        line += 1
                        col = 1
                    else:
                        col += 1
                else:
                    out.append(" ")
                    col += 1
                i += 1
            if not closed:
                raise _JSONCSyntaxError("unterminated block comment", start_line, start_col)
            continue

        out.append(ch)
        i += 1
        if ch == "\n":
            line += 1
            col = 1
        else:
            col += 1

    # Pass 2: replace valid trailing commas immediately before } or ] with spaces.
    nocomments = "".join(out)
    final: list[str] = []
    i = 0
    m = len(nocomments)
    prev_non_ws = ""
    while i < m:
        ch = nocomments[i]
        if ch == '"':
            final.append(ch)
            i += 1
            while i < m:
                sc = nocomments[i]
                final.append(sc)
                i += 1
                if sc == "\\" and i < m:
                    final.append(nocomments[i])
                    i += 1
                elif sc == '"':
                    break
            prev_non_ws = '"'
            continue
        if ch == ",":
            j = i + 1
            while j < m and nocomments[j] in (" ", "\t", "\r", "\n"):
                j += 1
            if (
                j < m
                and nocomments[j] in ("}", "]")
                and prev_non_ws not in ("", "[", "{", ",", ":")
            ):
                final.append(" ")
                i += 1
                continue
        final.append(ch)
        if ch not in (" ", "\t", "\r", "\n"):
            prev_non_ws = ch
        i += 1
    return "".join(final)


class _JSONCSyntaxError(Exception):
    def __init__(self, msg: str, lineno: int, colno: int) -> None:
        super().__init__(msg)
        self.msg = msg
        self.lineno = lineno
        self.colno = colno


def _validate_jsonc_text(text: str, display: str) -> None:
    try:
        stripped = _strip_jsonc(text)
    except _JSONCSyntaxError as exc:
        raise ValueError(
            _format_validation_error(
                "JSONC",
                display,
                exc.msg,
                lineno=exc.lineno,
                column=exc.colno,
                text=text,
            )
        ) from exc
    try:
        json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ValueError(
            _format_validation_error(
                "JSONC",
                display,
                exc.msg,
                lineno=exc.lineno,
                column=max(1, exc.colno),
                text=text,
            )
        ) from exc


def _validate_jsonc(data: bytes, display: str) -> None:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(
            _format_validation_error("JSONC", display, f"invalid UTF-8 ({exc})")
        ) from exc
    _validate_jsonc_text(text, display)


def _validate_json(
    resolved: Path, data: bytes, display: str, *, before: bytes | None = None
) -> None:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(
            _format_validation_error("JSON", display, f"invalid UTF-8 ({exc})")
        ) from exc
    try:
        json.loads(text)
    except json.JSONDecodeError as exc:
        prev = _load_before(resolved, before)
        if prev is not None:
            before_text = prev.decode("utf-8-sig", errors="replace")
            if "//" in before_text or "/*" in before_text:
                try:
                    json.loads(before_text)
                except json.JSONDecodeError:
                    # Existing .json file uses JSONC comments: validate as JSONC instead.
                    _validate_jsonc_text(text, display)
                    return
        raise ValueError(
            _format_validation_error(
                "JSON",
                display,
                exc.msg,
                lineno=exc.lineno,
                column=max(1, exc.colno),
                text=text,
            )
        ) from exc


def _validate_toml(data: bytes, display: str) -> None:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(
            _format_validation_error("TOML", display, f"invalid UTF-8 ({exc})")
        ) from exc
    try:
        tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        msg = str(exc)
        loc_match = _RE_TOML_LOC.search(msg)
        lineno: int | None = None
        column: int | None = None
        if loc_match is not None:
            lineno = int(loc_match.group(1))
            column = max(1, int(loc_match.group(2)))
        raise ValueError(
            _format_validation_error(
                "TOML",
                display,
                msg,
                lineno=lineno,
                column=column,
                text=text,
            )
        ) from exc


def _has_unquoted_yaml_template_braces(text: str) -> bool:
    """Return True if YAML text contains unquoted ``{{`` not preceded by ``$``."""
    for raw_line in text.splitlines():
        n = len(raw_line)
        i = 0
        while i < n:
            ch = raw_line[i]
            if ch == '"':
                i += 1
                while i < n:
                    if raw_line[i] == "\\":
                        i += 2
                        continue
                    if raw_line[i] == '"':
                        i += 1
                        break
                    i += 1
                continue
            if ch == "'":
                i += 1
                while i < n:
                    if raw_line[i] == "'":
                        if i + 1 < n and raw_line[i + 1] == "'":
                            i += 2
                            continue
                        i += 1
                        break
                    i += 1
                continue
            if ch == "#" and (i == 0 or raw_line[i - 1] in (" ", "\t")):
                break
            if ch == "{" and i + 1 < n and raw_line[i + 1] == "{":
                if i == 0 or raw_line[i - 1] != "$":
                    return True
                i += 2
                continue
            i += 1
    return False


def _is_yaml_template(resolved: Path, text: str) -> bool:
    if "{%" in text or "{{-" in text or "-}}" in text:
        return True
    if "{{" not in text:
        return False
    lower_parts = {part.lower() for part in resolved.parts}
    if lower_parts & {"templates", "charts"}:
        return True
    return _has_unquoted_yaml_template_braces(text)


def _validate_yaml(resolved: Path, data: bytes, display: str) -> None:
    if len(data) > _MAX_YAML_BYTES:
        return
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(
            _format_validation_error("YAML", display, f"invalid UTF-8 ({exc})")
        ) from exc
    if _is_yaml_template(resolved, text):
        return
    loader_cls: Any = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    try:
        list(yaml.compose_all(text, Loader=loader_cls))
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        lineno = (mark.line + 1) if mark is not None else None
        column = (mark.column + 1) if mark is not None else None
        problem = getattr(exc, "problem", None)
        context_note = getattr(exc, "context", None)
        if context_note and problem:
            msg = f"{context_note}: {problem}"
        elif problem:
            msg = str(problem)
        else:
            msg = str(exc).splitlines()[0] if str(exc) else "invalid YAML"
        raise ValueError(
            _format_validation_error(
                "YAML",
                display,
                msg,
                lineno=lineno,
                column=column,
                text=text,
            )
        ) from exc


def _validate_xml(data: bytes, display: str) -> None:
    if len(data) > _MAX_XML_BYTES:
        return
    if data.startswith(b"bplist") or b"\x00" in data:
        return
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        # Non-UTF-8 declared encodings (e.g. ISO-8859-1) skip cleanly.
        return
    lower = text.lower()
    if "<!entity" in lower:
        return
    if "{%" in text or "<%" in text or "{{" in text:
        return
    try:
        ET.fromstring(text)
    except ET.ParseError as exc:
        msg = str(exc)
        if "undefined entity" in msg.lower() and "<!doctype" in lower:
            return
        lineno: int | None = None
        column: int | None = None
        if exc.position is not None:
            lineno = max(1, exc.position[0])
            column = max(1, exc.position[1] + 1)
        raise ValueError(
            _format_validation_error(
                "XML",
                display,
                msg,
                lineno=lineno,
                column=column,
                text=text,
            )
        ) from exc


# ---------------------------------------------------------------------------
# Tier 2 — Pure-parse stdin subprocess validators
# ---------------------------------------------------------------------------


def _run_stdin_validator(
    cmd: list[str], data: bytes, *, env: dict[str, str]
) -> subprocess.CompletedProcess[bytes] | None:
    binary = shutil.which(cmd[0], path=env.get("PATH"))
    if binary is None:
        return None
    try:
        return subprocess.run(
            [binary, *cmd[1:]],
            input=data,
            capture_output=True,
            timeout=_SUBPROCESS_TIMEOUT_SECONDS,
            env=env,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def _shell_validator_command(resolved: Path, data: bytes, env: dict[str, str]) -> list[str] | None:
    head = data.split(b"\n", 1)[0]
    if head.startswith(b"\xef\xbb\xbf"):
        head = head[3:]
    first_line = head.decode("utf-8", errors="replace").strip()
    if first_line.startswith("#!"):
        shebang_body = first_line[2:].strip()
        parts = shebang_body.split()
        if not parts:
            return None
        interp = os.path.basename(parts[0])
        if interp == "env":
            interp = ""
            for token in parts[1:]:
                if token.startswith("-") or ("=" in token and not token.startswith("/")):
                    continue
                interp = os.path.basename(token)
                break
        if interp == "bash":
            return ["bash", "-n"]
        if interp == "zsh":
            return ["zsh", "-n"]
        if interp in {"sh", "dash"}:
            return ["sh", "-n"]
        # Non-POSIX shebang (e.g. fish, python, ruby, awk): skip.
        return None

    suffix = resolved.suffix.lower()
    if suffix == ".bash":
        return ["bash", "-n"]
    if suffix == ".zsh":
        return ["zsh", "-n"]
    # .sh without shebang defaults to bash -n when available so bashisms do not false-positive.
    if shutil.which("bash", path=env.get("PATH")) is not None:
        return ["bash", "-n"]
    return ["sh", "-n"]


def _validate_shell(
    resolved: Path, data: bytes, display: str, *, before: bytes | None = None
) -> None:
    if len(data) > _MAX_TIER2_BYTES or b"\x00" in data:
        return
    env = scrubbed_subprocess_env()
    cmd = _shell_validator_command(resolved, data, env)
    if cmd is None:
        return
    proc = _run_stdin_validator(cmd, data, env=env)
    if proc is None or proc.returncode == 0:
        return
    prev = _load_before(resolved, before)
    if prev is not None and len(prev) <= _MAX_TIER2_BYTES:
        prev_cmd = _shell_validator_command(resolved, prev, env) or cmd
        prev_proc = _run_stdin_validator(prev_cmd, prev, env=env)
        if prev_proc is None or prev_proc.returncode != 0:
            return

    text = data.decode("utf-8-sig", errors="replace")
    stderr = proc.stderr.decode("utf-8", errors="replace").strip()
    first_line = next((ln.strip() for ln in stderr.splitlines() if ln.strip()), "syntax error")
    lineno: int | None = None
    msg = first_line
    line_match = _RE_SHELL_LINE_ERR.match(first_line)
    if line_match is not None:
        lineno = int(line_match.group(1))
        msg = line_match.group(2).strip()
    else:
        plain_match = _RE_SHELL_PLAIN_ERR.match(first_line)
        if plain_match is not None:
            msg = plain_match.group(1).strip()
    raise ValueError(
        _format_validation_error(
            "Shell",
            display,
            msg,
            lineno=lineno,
            column=1 if lineno is not None else None,
            text=text,
        )
    )


def _validate_go_subprocess(
    resolved: Path, data: bytes, display: str, *, before: bytes | None = None
) -> bool:
    """Validate Go via ``gofmt -e`` on stdin. Return True if ``gofmt`` handled validation."""
    if len(data) > _MAX_TIER2_BYTES or b"\x00" in data:
        return True
    env = scrubbed_subprocess_env()
    if shutil.which("gofmt", path=env.get("PATH")) is None:
        return False
    proc = _run_stdin_validator(["gofmt", "-e"], data, env=env)
    if proc is None or proc.returncode == 0:
        return True
    prev = _load_before(resolved, before)
    if prev is not None and len(prev) <= _MAX_TIER2_BYTES:
        prev_proc = _run_stdin_validator(["gofmt", "-e"], prev, env=env)
        if prev_proc is None or prev_proc.returncode != 0:
            return True

    text = data.decode("utf-8-sig", errors="replace")
    stderr = proc.stderr.decode("utf-8", errors="replace")
    lineno: int | None = None
    column: int | None = None
    msg = "syntax error"
    for raw in stderr.splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        match = _RE_GOFMT_ERR.match(stripped)
        if match is not None:
            lineno = int(match.group(1))
            column = max(1, int(match.group(2)))
            msg = match.group(3).strip()
            break
        if msg == "syntax error":
            msg = stripped
    raise ValueError(
        _format_validation_error(
            "Go",
            display,
            msg,
            lineno=lineno,
            column=column,
            text=text,
        )
    )


def _validate_ruby(
    resolved: Path, data: bytes, display: str, *, before: bytes | None = None
) -> None:
    if len(data) > _MAX_TIER2_BYTES or b"\x00" in data:
        return
    env = scrubbed_subprocess_env()
    cmd = ["ruby", "-c", "-"]
    proc = _run_stdin_validator(cmd, data, env=env)
    if proc is None or proc.returncode == 0:
        return
    prev = _load_before(resolved, before)
    if prev is not None and len(prev) <= _MAX_TIER2_BYTES:
        prev_proc = _run_stdin_validator(cmd, prev, env=env)
        if prev_proc is None or prev_proc.returncode != 0:
            return

    text = data.decode("utf-8-sig", errors="replace")
    stderr = proc.stderr.decode("utf-8", errors="replace")
    lineno: int | None = None
    msg = "syntax error"
    fallback_loc: tuple[int, str] | None = None
    for raw in stderr.splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        match = _RE_RUBY_ERR.match(stripped)
        if match is not None:
            cand_line = int(match.group(1))
            cand_msg = match.group(2).strip()
            if "error" in cand_msg.lower():
                lineno = cand_line
                msg = cand_msg
                break
            if fallback_loc is None:
                fallback_loc = (cand_line, cand_msg)
        elif msg == "syntax error":
            msg = stripped
    if lineno is None and fallback_loc is not None:
        lineno, msg = fallback_loc
    raise ValueError(
        _format_validation_error(
            "Ruby",
            display,
            msg,
            lineno=lineno,
            column=1 if lineno is not None else None,
            text=text,
        )
    )


def _validate_php(
    resolved: Path, data: bytes, display: str, *, before: bytes | None = None
) -> None:
    if len(data) > _MAX_TIER2_BYTES or b"\x00" in data:
        return
    env = scrubbed_subprocess_env()
    cmd = ["php", "-n", "-l"]
    proc = _run_stdin_validator(cmd, data, env=env)
    if proc is None or proc.returncode == 0:
        return
    prev = _load_before(resolved, before)
    if prev is not None and len(prev) <= _MAX_TIER2_BYTES:
        prev_proc = _run_stdin_validator(cmd, prev, env=env)
        if prev_proc is None or prev_proc.returncode != 0:
            return

    text = data.decode("utf-8-sig", errors="replace")
    combined = (proc.stderr + b"\n" + proc.stdout).decode("utf-8", errors="replace")
    lineno: int | None = None
    msg = "syntax error"
    match = _RE_PHP_ERR.search(combined)
    if match is not None:
        msg = match.group(1).strip()
        lineno = int(match.group(2))
    else:
        for raw in combined.splitlines():
            stripped = raw.strip()
            if stripped and not stripped.lower().startswith("errors parsing"):
                msg = stripped
                break
    raise ValueError(
        _format_validation_error(
            "PHP",
            display,
            msg,
            lineno=lineno,
            column=1 if lineno is not None else None,
            text=text,
        )
    )


# ---------------------------------------------------------------------------
# Tier 3 — Fast language-aware lexical structural validator
# ---------------------------------------------------------------------------


def _looks_like_jsx(text: str) -> bool:
    """Detect JSX syntax in ``.js`` files without tripping on HTML inside quoted strings."""
    if _RE_JS_JSX_REACT_IMPORT.search(text):
        return True
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        stripped = _RE_QUOTED_SINGLE_LINE.sub('""', line)
        stripped = _RE_LINE_COMMENT.sub("", stripped)
        cleaned_lines.append(stripped)
    cleaned = "\n".join(cleaned_lines)
    return _RE_JS_JSX_TAG.search(cleaned) is not None


def _validate_tier3(
    resolved: Path,
    data: bytes,
    display: str,
    *,
    mode: str,
    language: str,
    before: bytes | None = None,
) -> None:
    if len(data) > _MAX_TIER3_BYTES or b"\x00" in data:
        return
    text = data.decode("utf-8-sig", errors="replace")
    if mode == "js_maybe_jsx":
        if _looks_like_jsx(text):
            return
        mode = "js"

    failure = _lex_check(text, mode)
    if failure is None:
        return

    # Safety valve: fail open if existing file already failed the same lexical check.
    prev = _load_before(resolved, before)
    if prev is not None and len(prev) <= _MAX_TIER3_BYTES and b"\x00" not in prev:
        prev_text = prev.decode("utf-8-sig", errors="replace")
        if _lex_check(prev_text, mode) is not None:
            return

    raise ValueError(
        _format_validation_error(
            language,
            display,
            failure.message,
            lineno=failure.lineno,
            column=failure.column,
            text=text,
        )
    )


def _lex_check(text: str, mode: str) -> _LexFailure | None:
    if mode == "js":
        return _lex_js(text)
    if mode == "rust":
        return _lex_rust(text)
    if mode == "go":
        return _lex_go(text)
    if mode == "cpp":
        return _lex_cpp(text)
    if mode == "java":
        return _lex_java(text)
    if mode == "kotlin":
        return _lex_kotlin(text)
    if mode == "swift":
        return _lex_swift(text)
    if mode == "csharp":
        return _lex_csharp(text)
    if mode == "zig":
        return _lex_zig(text)
    if mode in {"css", "scss", "less"}:
        return _lex_css(
            text,
            allow_line_comments=(mode in {"scss", "less"}),
            allow_scss_interp=(mode == "scss"),
        )
    return None


def _advance(text: str, pos: int, end: int, line: int, col: int) -> tuple[int, int, int]:
    """Advance ``(pos, line, col)`` to ``end``."""
    chunk = text[pos:end]
    newlines = chunk.count("\n")
    if newlines:
        line += newlines
        col = len(chunk) - chunk.rfind("\n")
    else:
        col += len(chunk)
    return end, line, col


def _skip_line_comment(text: str, i: int, n: int, line: int, col: int, *, splice: bool = False) -> tuple[int, int, int]:
    while i < n:
        ch = text[i]
        if ch == "\n":
            break
        if splice and ch == "\\" and i + 1 < n:
            if text[i + 1] == "\n":
                i += 2
                line += 1
                col = 1
                continue
            if text[i + 1] == "\r" and i + 2 < n and text[i + 2] == "\n":
                i += 3
                line += 1
                col = 1
                continue
        i += 1
        col += 1
    return i, line, col


def _skip_block_comment(
    text: str, i: int, n: int, line: int, col: int, *, nested: bool = False
) -> tuple[int, int, int, _LexFailure | None]:
    start_line, start_col = line, col
    i += 2
    col += 2
    depth = 1
    while i < n:
        ch = text[i]
        if nested and ch == "/" and i + 1 < n and text[i + 1] == "*":
            depth += 1
            i += 2
            col += 2
            continue
        if ch == "*" and i + 1 < n and text[i + 1] == "/":
            depth -= 1
            i += 2
            col += 2
            if depth == 0:
                return i, line, col, None
            continue
        i += 1
        if ch == "\n":
            line += 1
            col = 1
        else:
            col += 1
    return i, line, col, _LexFailure("unclosed block comment '/*'", start_line, start_col)


def _skip_quoted_string(
    text: str,
    i: int,
    n: int,
    line: int,
    col: int,
    quote: str,
    *,
    multiline: bool = False,
    line_continuation: bool = False,
    label: str = "string literal",
) -> tuple[int, int, int, _LexFailure | None]:
    start_line, start_col = line, col
    i += 1
    col += 1
    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 1
            col += 1
            if i >= n:
                break
            esc = text[i]
            if esc == "\n":
                i += 1
                line += 1
                col = 1
                if not (multiline or line_continuation):
                    return i, line, col, _LexFailure(f"unclosed {label}", start_line, start_col)
                continue
            if esc == "\r" and i + 1 < n and text[i + 1] == "\n":
                i += 2
                line += 1
                col = 1
                if not (multiline or line_continuation):
                    return i, line, col, _LexFailure(f"unclosed {label}", start_line, start_col)
                continue
            i += 1
            col += 1
            continue
        if ch == quote:
            i += 1
            col += 1
            return i, line, col, None
        if ch == "\n":
            if not multiline:
                return i, line, col, _LexFailure(f"unclosed {label}", start_line, start_col)
            i += 1
            line += 1
            col = 1
            continue
        i += 1
        col += 1
    return i, line, col, _LexFailure(f"unclosed {label}", start_line, start_col)


def _check_close_delim(
    delims: list[tuple[str, int, int]], close_ch: str, line: int, col: int
) -> _LexFailure | None:
    expected_open = _CLOSE_TO_OPEN[close_ch]
    if not delims:
        return _LexFailure(f"unexpected closing '{close_ch}'", line, col)
    top, open_line, _ = delims[-1]
    if top != expected_open:
        expected_close = _OPEN_TO_CLOSE.get(top, "}")
        return _LexFailure(
            f"mismatched closing '{close_ch}' (expected '{expected_close}' for '{top}' opened on line {open_line})",
            line,
            col,
        )
    delims.pop()
    return None


def _check_unclosed_delims(delims: list[tuple[str, int, int]]) -> _LexFailure | None:
    if not delims:
        return None
    top, open_line, open_col = delims[-1]
    return _LexFailure(f"unclosed '{top}'", open_line, open_col)


def _is_ident_start(ch: str) -> bool:
    return ch.isalpha() or ch in ("_", "$")


def _is_ident_part(ch: str) -> bool:
    return ch.isalnum() or ch in ("_", "$")


# ---- JS / TS Lexer ----


def _try_scan_js_regex(text: str, i: int, n: int, line: int, col: int) -> tuple[int, int, int] | None:
    """Speculatively scan ``/pattern/flags``; return new position or None if not a regex."""
    j = i + 1
    c = col + 1
    in_class = False
    while j < n:
        ch = text[j]
        if ch in ("\n", "\r"):
            return None
        if ch == "\\":
            if j + 1 >= n or text[j + 1] in ("\n", "\r"):
                return None
            j += 2
            c += 2
            continue
        if ch == "[" and not in_class:
            in_class = True
            j += 1
            c += 1
            continue
        if ch == "]" and in_class:
            in_class = False
            j += 1
            c += 1
            continue
        if ch == "/" and not in_class:
            j += 1
            c += 1
            while j < n and text[j].isalpha():
                j += 1
                c += 1
            return j, line, c
        j += 1
        c += 1
    return None


def _lex_js(text: str) -> _LexFailure | None:
    n = len(text)
    i = 0
    line = 1
    col = 1
    if text.startswith("#!"):
        i, line, col = _skip_line_comment(text, 2, n, 1, 3)

    # Stack entries: (kind, line, col) where kind in "(", "[", "{", "${"
    delims: list[tuple[str, int, int]] = []
    # Parallel stack for "(" control-header flag (if/while/for/with)
    paren_is_control: list[bool] = []
    # Stack of active template literal start positions
    template_starts: list[tuple[int, int]] = []

    in_template = False
    prev_token = "start"  # "start" | "open" | "punct" | "value" | "keyword"
    prev_ident = ""

    while i < n:
        if in_template:
            ch = text[i]
            if ch == "\\":
                if i + 1 < n:
                    esc = text[i + 1]
                    i += 2
                    if esc == "\n":
                        line += 1
                        col = 1
                    else:
                        col += 2
                else:
                    i += 1
                    col += 1
                continue
            if ch == "`":
                i += 1
                col += 1
                template_starts.pop()
                in_template = False
                prev_token = "value"
                prev_ident = ""
                continue
            if ch == "$" and i + 1 < n and text[i + 1] == "{":
                delims.append(("${", line, col))
                i += 2
                col += 2
                in_template = False
                prev_token = "open"
                prev_ident = ""
                continue
            i += 1
            if ch == "\n":
                line += 1
                col = 1
            else:
                col += 1
            continue

        ch = text[i]
        if ch in (" ", "\t", "\r", "\f", "\v"):
            i += 1
            col += 1
            continue
        if ch == "\n":
            i += 1
            line += 1
            col = 1
            continue

        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i, line, col = _skip_line_comment(text, i + 2, n, line, col + 2)
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i, line, col, err = _skip_block_comment(text, i, n, line, col, nested=False)
            if err is not None:
                return err
            continue

        if ch in ("'", '"'):
            i, line, col, err = _skip_quoted_string(
                text, i, n, line, col, ch, line_continuation=True
            )
            if err is not None:
                return err
            prev_token = "value"
            prev_ident = ""
            continue

        if ch == "`":
            template_starts.append((line, col))
            i += 1
            col += 1
            in_template = True
            continue

        if ch == "/":
            can_be_regex = prev_token in {"start", "open", "punct"} or (
                prev_token == "keyword" and prev_ident in _JS_REGEX_PRECEDING_KEYWORDS
            )
            if can_be_regex:
                regex_end = _try_scan_js_regex(text, i, n, line, col)
                if regex_end is not None:
                    i, line, col = regex_end
                    prev_token = "value"
                    prev_ident = ""
                    continue
            i += 1
            col += 1
            prev_token = "punct"
            prev_ident = ""
            continue

        if ch in ("(", "[", "{"):
            delims.append((ch, line, col))
            if ch == "(":
                paren_is_control.append(
                    prev_token == "keyword" and prev_ident in _JS_CONTROL_PAREN_KEYWORDS
                )
            i += 1
            col += 1
            prev_token = "open"
            prev_ident = ""
            continue

        if ch in (")", "]", "}"):
            if ch == "}" and delims and delims[-1][0] == "${":
                delims.pop()
                i += 1
                col += 1
                in_template = True
                continue
            err = _check_close_delim(delims, ch, line, col)
            if err is not None:
                return err
            if ch == ")":
                was_control = paren_is_control.pop() if paren_is_control else False
                prev_token = "punct" if was_control else "value"
            elif ch == "}":
                prev_token = "punct"
            else:
                prev_token = "value"
            prev_ident = ""
            i += 1
            col += 1
            continue

        if ch == "." and not (i + 1 < n and text[i + 1].isdigit()):
            i += 1
            col += 1
            prev_token = "dot"
            prev_ident = ""
            continue

        if _is_ident_start(ch):
            start = i
            i += 1
            col += 1
            while i < n and _is_ident_part(text[i]):
                i += 1
                col += 1
            ident = text[start:i]
            if prev_token != "dot" and (
                ident in _JS_REGEX_PRECEDING_KEYWORDS or ident in _JS_CONTROL_PAREN_KEYWORDS
            ):
                prev_token = "keyword"
            else:
                prev_token = "value"
            prev_ident = ident
            continue

        if ch.isdigit():
            i += 1
            col += 1
            while i < n and (text[i].isalnum() or text[i] in ("_", ".")):
                i += 1
                col += 1
            prev_token = "value"
            prev_ident = ""
            continue

        if ch in ("+", "-") and i + 1 < n and text[i + 1] == ch:
            i += 2
            col += 2
            prev_token = "value"
            prev_ident = ""
            continue

        if ch == "=" and i + 1 < n and text[i + 1] == ">":
            i += 2
            col += 2
            prev_token = "punct"
            prev_ident = ""
            continue

        if ch == "!":
            if i + 1 < n and text[i + 1] == "=":
                step = 3 if (i + 2 < n and text[i + 2] == "=") else 2
                i += step
                col += step
                prev_token = "punct"
                prev_ident = ""
                continue
            i += 1
            col += 1
            # TypeScript postfix non-null assertion (a!, foo()!, arr[0]!) keeps value context
            # so a following '/' is parsed as division; prefix '!' keeps punct context for regexes.
            if prev_token != "value":
                prev_token = "punct"
            prev_ident = ""
            continue

        i += 1
        col += 1
        prev_token = "punct"
        prev_ident = ""

    if in_template and template_starts:
        tl, tc = template_starts[-1]
        return _LexFailure("unclosed template literal", tl, tc)
    if delims:
        top, ol, oc = delims[-1]
        if top == "${":
            return _LexFailure("unclosed template expression '${'", ol, oc)
        return _LexFailure(f"unclosed '{top}'", ol, oc)
    return None


# ---- Rust Lexer ----


def _try_scan_rust_raw_string(
    text: str, i: int, n: int, line: int, col: int
) -> tuple[int, int, int, _LexFailure | None] | None:
    """Scan ``r"..."``, ``r#"..."#``, ``br#"..."#``, ``cr#"..."#``; return None if not a raw string."""
    start_line, start_col = line, col
    j = i
    if text[j] in ("b", "c"):
        if j + 1 >= n or text[j + 1] != "r":
            return None
        j += 2
    elif text[j] == "r":
        j += 1
    else:
        return None

    hashes = 0
    while j < n and text[j] == "#":
        hashes += 1
        j += 1
    if j >= n or text[j] != '"':
        return None

    j += 1  # consume opening "
    cur_line, cur_col = line, col + (j - i)
    closer = '"' + ("#" * hashes)
    end_idx = text.find(closer, j)
    if end_idx == -1:
        return n, cur_line, cur_col, _LexFailure("unclosed raw string literal", start_line, start_col)
    end_pos = end_idx + len(closer)
    new_i, new_line, new_col = _advance(text, j, end_pos, cur_line, cur_col)
    return new_i, new_line, new_col, None


def _try_scan_rust_char_literal(
    text: str, i: int, n: int, line: int, col: int
) -> tuple[int, int, int, _LexFailure | None] | None:
    """Distinguish Rust char/byte literals from lifetimes and labels."""
    # Escaped char literal: '\n', '\'', '\\', '\x7f', '\u{...}'
    if i + 1 < n and text[i + 1] == "\\":
        start_line, start_col = line, col
        j = i + 2
        if j >= n or text[j] in ("\n", "\r"):
            return i + 1, line, col + 1, _LexFailure("unclosed char literal", start_line, start_col)
        esc = text[j]
        if esc == "x":
            if (
                j + 3 < n
                and text[j + 1] in _HEX_DIGITS
                and text[j + 2] in _HEX_DIGITS
                and text[j + 3] == "'"
            ):
                return j + 4, line, col + (j + 4 - i), None
            return j, line, col + 2, _LexFailure("unclosed char literal", start_line, start_col)
        if esc == "u" and j + 1 < n and text[j + 1] == "{":
            k = j + 2
            while k < n and (text[k] in _HEX_DIGITS or text[k] == "_"):
                k += 1
            if k < n and text[k] == "}" and k + 1 < n and text[k + 1] == "'":
                return k + 2, line, col + (k + 2 - i), None
            return k, line, col + (k - i), _LexFailure("unclosed char literal", start_line, start_col)
        if j + 1 < n and text[j + 1] == "'":
            return j + 2, line, col + (j + 2 - i), None
        return j, line, col + 2, _LexFailure("unclosed char literal", start_line, start_col)

    # Single-character literal: 'x', '(', '"', etc.
    if i + 2 < n and text[i + 1] not in ("'", "\\", "\n", "\r") and text[i + 2] == "'":
        return i + 3, line, col + 3, None

    # Otherwise it is a lifetime ('a, 'static, '_) or loop label ('outer).
    return None


def _lex_rust(text: str) -> _LexFailure | None:
    n = len(text)
    i = 0
    line = 1
    col = 1
    # Line-1 shebang (must not match inner attribute #![...]).
    if text.startswith("#!") and not re.match(r"^#!\s*\[", text):
        i, line, col = _skip_line_comment(text, 2, n, 1, 3)

    delims: list[tuple[str, int, int]] = []
    while i < n:
        ch = text[i]
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i, line, col = _skip_line_comment(text, i + 2, n, line, col + 2)
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i, line, col, err = _skip_block_comment(text, i, n, line, col, nested=True)
            if err is not None:
                return err
            continue
        if ch in ("r", "b", "c") and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            raw = _try_scan_rust_raw_string(text, i, n, line, col)
            if raw is not None:
                i, line, col, err = raw
                if err is not None:
                    return err
                continue
            # Raw identifier r#type: skip r# cleanly.
            if ch == "r" and i + 1 < n and text[i + 1] == "#":
                i += 2
                col += 2
                continue
        if ch == '"':
            i, line, col, err = _skip_quoted_string(
                text, i, n, line, col, '"', multiline=True
            )
            if err is not None:
                return err
            continue
        if ch == "'":
            char_res = _try_scan_rust_char_literal(text, i, n, line, col)
            if char_res is not None:
                i, line, col, err = char_res
                if err is not None:
                    return err
                continue
            i += 1
            col += 1
            if i < n and (text[i].isalpha() or text[i] == "_"):
                while i < n and (text[i].isalnum() or text[i] == "_"):
                    i += 1
                    col += 1
            continue
        if ch in ("(", "[", "{"):
            delims.append((ch, line, col))
            i += 1
            col += 1
            continue
        if ch in (")", "]", "}"):
            err = _check_close_delim(delims, ch, line, col)
            if err is not None:
                return err
            i += 1
            col += 1
            continue
        i += 1
        if ch == "\n":
            line += 1
            col = 1
        else:
            col += 1
    return _check_unclosed_delims(delims)


# ---- Go Lexer (fallback when gofmt absent) ----


def _lex_go(text: str) -> _LexFailure | None:
    n = len(text)
    i = 0
    line = 1
    col = 1
    delims: list[tuple[str, int, int]] = []
    while i < n:
        ch = text[i]
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i, line, col = _skip_line_comment(text, i + 2, n, line, col + 2)
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i, line, col, err = _skip_block_comment(text, i, n, line, col, nested=False)
            if err is not None:
                return err
            continue
        if ch in ('"', "'"):
            label = "string literal" if ch == '"' else "rune literal"
            i, line, col, err = _skip_quoted_string(text, i, n, line, col, ch, label=label)
            if err is not None:
                return err
            continue
        if ch == "`":
            start_line, start_col = line, col
            end_idx = text.find("`", i + 1)
            if end_idx == -1:
                return _LexFailure("unclosed raw string literal", start_line, start_col)
            i, line, col = _advance(text, i, end_idx + 1, line, col)
            continue
        if ch in ("(", "[", "{"):
            delims.append((ch, line, col))
            i += 1
            col += 1
            continue
        if ch in (")", "]", "}"):
            err = _check_close_delim(delims, ch, line, col)
            if err is not None:
                return err
            i += 1
            col += 1
            continue
        i += 1
        if ch == "\n":
            line += 1
            col = 1
        else:
            col += 1
    return _check_unclosed_delims(delims)


# ---- C / C++ Lexer ----


def _try_scan_cpp_raw_string(
    text: str, i: int, n: int, line: int, col: int
) -> tuple[int, int, int, _LexFailure | None] | None:
    """Scan C++11 raw string ``R"delim(...)delim"`` starting at the opening ``"``."""
    start_line, start_col = line, col
    j = i + 1
    delim_start = j
    while j < n and text[j] != "(":
        dc = text[j]
        if dc in (" ", "\t", "\r", "\n", ")", "\\") or (j - delim_start) > 16:
            return None
        j += 1
    if j >= n or text[j] != "(":
        return None
    delim = text[delim_start:j]
    closer = f"){delim}\""
    body_start = j + 1
    end_idx = text.find(closer, body_start)
    if end_idx == -1:
        return n, line, col, _LexFailure("unclosed raw string literal", start_line, start_col)
    end_pos = end_idx + len(closer)
    new_i, new_line, new_col = _advance(text, i, end_pos, line, col)
    return new_i, new_line, new_col, None


def _lex_cpp(text: str) -> _LexFailure | None:
    n = len(text)
    has_conditional_pp = _RE_C_CONDITIONAL_PP.search(text) is not None
    i = 0
    line = 1
    col = 1
    at_line_start = True
    delims: list[tuple[str, int, int]] = []

    while i < n:
        ch = text[i]
        if at_line_start and ch in (" ", "\t"):
            i += 1
            col += 1
            continue
        if at_line_start and ch == "#":
            # Skip #error / #warning / #include lines so apostrophes in messages never false-positive.
            j = i + 1
            while j < n and text[j] in (" ", "\t"):
                j += 1
            d_start = j
            while j < n and text[j].isalpha():
                j += 1
            directive = text[d_start:j]
            if directive in {"error", "warning", "include"}:
                i, line, col = _skip_line_comment(text, j, n, line, col + (j - i), splice=True)
                at_line_start = False
                continue
            at_line_start = False
            i += 1
            col += 1
            continue

        if ch == "\n":
            i += 1
            line += 1
            col = 1
            at_line_start = True
            continue
        if ch != "\r":
            at_line_start = False

        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i, line, col = _skip_line_comment(text, i + 2, n, line, col + 2, splice=True)
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i, line, col, err = _skip_block_comment(text, i, n, line, col, nested=False)
            if err is not None:
                return err
            continue

        # Numeric literals with C++14 digit separators (e.g. 1'000'000, 0xFF'FF).
        if ch.isdigit() or (ch == "." and i + 1 < n and text[i + 1].isdigit()):
            i += 1
            col += 1
            while i < n:
                nc = text[i]
                if nc.isalnum() or nc in ("_", "."):
                    i += 1
                    col += 1
                elif nc == "'" and i + 1 < n and text[i + 1].isalnum():
                    i += 2
                    col += 2
                else:
                    break
            continue

        # Identifiers + C++11 raw string prefix (R"...", u8R"...", uR"...", UR"...", LR"...").
        if ch.isalpha() or ch == "_":
            start = i
            i += 1
            col += 1
            while i < n and (text[i].isalnum() or text[i] == "_"):
                i += 1
                col += 1
            ident = text[start:i]
            if ident in {"R", "LR", "uR", "UR", "u8R"} and i < n and text[i] == '"':
                raw = _try_scan_cpp_raw_string(text, i, n, line, col)
                if raw is not None:
                    i, line, col, err = raw
                    if err is not None:
                        if has_conditional_pp:
                            continue
                        return err
                    continue
            continue

        if ch in ('"', "'"):
            label = "string literal" if ch == '"' else "char literal"
            i, line, col, err = _skip_quoted_string(
                text, i, n, line, col, ch, line_continuation=True, label=label
            )
            if err is not None and not has_conditional_pp:
                return err
            continue

        if ch in ("(", "[", "{"):
            delims.append((ch, line, col))
            i += 1
            col += 1
            continue
        if ch in (")", "]", "}"):
            if not has_conditional_pp:
                err = _check_close_delim(delims, ch, line, col)
                if err is not None:
                    return err
            elif delims and delims[-1][0] == _CLOSE_TO_OPEN[ch]:
                delims.pop()
            i += 1
            col += 1
            continue

        i += 1
        col += 1

    if has_conditional_pp:
        return None
    return _check_unclosed_delims(delims)


# ---- Java Lexer ----


def _skip_triple_quoted_escaped(
    text: str, i: int, n: int, line: int, col: int, *, label: str = "text block"
) -> tuple[int, int, int, _LexFailure | None]:
    start_line, start_col = line, col
    i += 3
    col += 3
    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 1
            col += 1
            if i < n:
                esc = text[i]
                i += 1
                if esc == "\n":
                    line += 1
                    col = 1
                else:
                    col += 1
            continue
        if text.startswith('"""', i):
            i += 3
            col += 3
            return i, line, col, None
        i += 1
        if ch == "\n":
            line += 1
            col = 1
        else:
            col += 1
    return i, line, col, _LexFailure(f"unclosed {label}", start_line, start_col)


def _lex_java(text: str) -> _LexFailure | None:
    n = len(text)
    i = 0
    line = 1
    col = 1
    delims: list[tuple[str, int, int]] = []
    while i < n:
        ch = text[i]
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i, line, col = _skip_line_comment(text, i + 2, n, line, col + 2)
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i, line, col, err = _skip_block_comment(text, i, n, line, col, nested=False)
            if err is not None:
                return err
            continue
        if ch == '"' and text.startswith('"""', i):
            i, line, col, err = _skip_triple_quoted_escaped(text, i, n, line, col)
            if err is not None:
                return err
            continue
        if ch in ('"', "'"):
            label = "string literal" if ch == '"' else "char literal"
            i, line, col, err = _skip_quoted_string(text, i, n, line, col, ch, label=label)
            if err is not None:
                return err
            continue
        if ch in ("(", "[", "{"):
            delims.append((ch, line, col))
            i += 1
            col += 1
            continue
        if ch in (")", "]", "}"):
            err = _check_close_delim(delims, ch, line, col)
            if err is not None:
                return err
            i += 1
            col += 1
            continue
        i += 1
        if ch == "\n":
            line += 1
            col = 1
        else:
            col += 1
    return _check_unclosed_delims(delims)


# ---- Kotlin Lexer ----


def _lex_kotlin(text: str) -> _LexFailure | None:
    n = len(text)
    i = 0
    line = 1
    col = 1
    if text.startswith("#!"):
        i, line, col = _skip_line_comment(text, 2, n, 1, 3)

    delims: list[tuple[str, int, int]] = []
    # Active string contexts: (is_raw, start_line, start_col)
    str_stack: list[tuple[bool, int, int]] = []
    in_string = False

    while i < n:
        if in_string:
            is_raw, sl, sc = str_stack[-1]
            ch = text[i]
            if is_raw:
                if text.startswith('"""', i):
                    # In Kotlin, extra trailing quotes belong to the string content (e.g. """" -> """).
                    q_end = i + 3
                    while q_end < n and text[q_end] == '"':
                        q_end += 1
                    col += q_end - i
                    i = q_end
                    str_stack.pop()
                    in_string = False
                    continue
                if ch == "$" and i + 1 < n and text[i + 1] == "{":
                    delims.append(("${", line, col))
                    i += 2
                    col += 2
                    in_string = False
                    continue
                i += 1
                if ch == "\n":
                    line += 1
                    col = 1
                else:
                    col += 1
                continue
            # Regular Kotlin "..." string
            if ch == "\\":
                if i + 1 < n:
                    esc = text[i + 1]
                    i += 2
                    if esc == "\n":
                        return _LexFailure("unclosed string literal", sl, sc)
                    col += 2
                else:
                    return _LexFailure("unclosed string literal", sl, sc)
                continue
            if ch == '"':
                i += 1
                col += 1
                str_stack.pop()
                in_string = False
                continue
            if ch == "$" and i + 1 < n and text[i + 1] == "{":
                delims.append(("${", line, col))
                i += 2
                col += 2
                in_string = False
                continue
            if ch == "\n":
                return _LexFailure("unclosed string literal", sl, sc)
            i += 1
            col += 1
            continue

        ch = text[i]
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i, line, col = _skip_line_comment(text, i + 2, n, line, col + 2)
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i, line, col, err = _skip_block_comment(text, i, n, line, col, nested=True)
            if err is not None:
                return err
            continue
        if ch == '"' and text.startswith('"""', i):
            str_stack.append((True, line, col))
            i += 3
            col += 3
            in_string = True
            continue
        if ch == '"':
            str_stack.append((False, line, col))
            i += 1
            col += 1
            in_string = True
            continue
        if ch == "'":
            i, line, col, err = _skip_quoted_string(
                text, i, n, line, col, "'", label="char literal"
            )
            if err is not None:
                return err
            continue
        if ch == "`":
            # Kotlin backtick-escaped identifier (e.g. fun `doesn't fail (1)`()).
            start_line, start_col = line, col
            end_idx = text.find("`", i + 1)
            nl_idx = text.find("\n", i + 1)
            if end_idx == -1 or (nl_idx != -1 and nl_idx < end_idx):
                return _LexFailure("unclosed backtick identifier", start_line, start_col)
            col += end_idx + 1 - i
            i = end_idx + 1
            continue
        if ch in ("(", "[", "{"):
            delims.append((ch, line, col))
            i += 1
            col += 1
            continue
        if ch in (")", "]", "}"):
            if ch == "}" and delims and delims[-1][0] == "${":
                delims.pop()
                i += 1
                col += 1
                in_string = True
                continue
            err = _check_close_delim(delims, ch, line, col)
            if err is not None:
                return err
            i += 1
            col += 1
            continue
        i += 1
        if ch == "\n":
            line += 1
            col = 1
        else:
            col += 1

    if in_string and str_stack:
        is_raw, sl, sc = str_stack[-1]
        label = "raw string literal" if is_raw else "string literal"
        return _LexFailure(f"unclosed {label}", sl, sc)
    if delims:
        top, ol, oc = delims[-1]
        if top == "${":
            return _LexFailure("unclosed string template '${'", ol, oc)
        return _LexFailure(f"unclosed '{top}'", ol, oc)
    return None


# ---- Swift Lexer ----


def _try_scan_swift_bare_regex(
    text: str, i: int, n: int, line: int, col: int
) -> tuple[int, int, int] | None:
    """Speculatively scan a single-line Swift bare ``/.../`` regex literal (SE-0354)."""
    j = i + 1
    if j >= n or text[j] in (" ", "\t", "\r", "\n", "/", "*"):
        return None
    c = col + 1
    in_class = False
    while j < n:
        ch = text[j]
        if ch in ("\n", "\r"):
            return None
        if ch == "\\":
            if j + 1 >= n or text[j + 1] in ("\n", "\r"):
                return None
            j += 2
            c += 2
            continue
        if ch == "[" and not in_class:
            in_class = True
            j += 1
            c += 1
            continue
        if ch == "]" and in_class:
            in_class = False
            j += 1
            c += 1
            continue
        if ch == "/" and not in_class:
            return j + 1, line, c + 1
        j += 1
        c += 1
    return None


def _lex_swift(text: str) -> _LexFailure | None:
    n = len(text)
    has_conditional_pp = _RE_SWIFT_CONDITIONAL_PP.search(text) is not None
    i = 0
    line = 1
    col = 1
    if text.startswith("#!"):
        i, line, col = _skip_line_comment(text, 2, n, 1, 3)

    delims: list[tuple[str, int, int]] = []
    # Active Swift strings: (hashes, is_triple, start_line, start_col)
    str_stack: list[tuple[int, bool, int, int]] = []
    in_string = False
    prev_token = "start"  # "start" | "open" | "punct" | "value" | "keyword" | "dot"
    prev_ident = ""

    while i < n:
        if in_string:
            hashes, is_triple, sl, sc = str_stack[-1]
            escape_prefix = "\\" + ("#" * hashes)
            closer = ('"""' if is_triple else '"') + ("#" * hashes)
            if text.startswith(escape_prefix, i):
                after_esc = i + len(escape_prefix)
                if after_esc < n and text[after_esc] == "(":
                    delims.append(("\\(", line, col))
                    col += len(escape_prefix) + 1
                    i = after_esc + 1
                    in_string = False
                    prev_token = "open"
                    prev_ident = ""
                    continue
                if after_esc < n:
                    esc_ch = text[after_esc]
                    i = after_esc + 1
                    if esc_ch == "\n":
                        line += 1
                        col = 1
                    else:
                        col += len(escape_prefix) + 1
                    continue
                break
            if text.startswith(closer, i):
                col += len(closer)
                i += len(closer)
                str_stack.pop()
                in_string = False
                prev_token = "value"
                prev_ident = ""
                continue
            ch = text[i]
            if ch == "\n":
                if not is_triple:
                    if not has_conditional_pp:
                        return _LexFailure("unclosed string literal", sl, sc)
                    str_stack.pop()
                    in_string = False
                    prev_token = "value"
                    prev_ident = ""
                i += 1
                line += 1
                col = 1
                continue
            i += 1
            col += 1
            continue

        ch = text[i]
        if ch in (" ", "\t", "\r", "\f", "\v"):
            i += 1
            col += 1
            continue
        if ch == "\n":
            i += 1
            line += 1
            col = 1
            continue

        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i, line, col = _skip_line_comment(text, i + 2, n, line, col + 2)
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i, line, col, err = _skip_block_comment(text, i, n, line, col, nested=True)
            if err is not None:
                return err
            continue

        # Extended string delimiters #"..."#, #"""..."""#, or multiline extended regex #/.../#.
        if ch == "#":
            j = i
            while j < n and text[j] == "#":
                j += 1
            hashes = j - i
            if j < n and text[j] == '"':
                is_triple = text.startswith('"""', j)
                str_stack.append((hashes, is_triple, line, col))
                advance_len = hashes + (3 if is_triple else 1)
                i += advance_len
                col += advance_len
                in_string = True
                continue
            if j < n and text[j] == "/":
                regex_closer = "/" + ("#" * hashes)
                end_idx = text.find(regex_closer, j + 1)
                if end_idx != -1:
                    end_pos = end_idx + len(regex_closer)
                    i, line, col = _advance(text, i, end_pos, line, col)
                    prev_token = "value"
                    prev_ident = ""
                    continue
            col += hashes
            i = j
            prev_token = "punct"
            prev_ident = ""
            continue

        if ch == '"':
            is_triple = text.startswith('"""', i)
            str_stack.append((0, is_triple, line, col))
            advance_len = 3 if is_triple else 1
            i += advance_len
            col += advance_len
            in_string = True
            continue

        if ch == "/":
            can_be_regex = prev_token in {"start", "open", "punct"} or (
                prev_token == "keyword" and prev_ident in _SWIFT_REGEX_PRECEDING_KEYWORDS
            )
            if can_be_regex:
                regex_end = _try_scan_swift_bare_regex(text, i, n, line, col)
                if regex_end is not None:
                    i, line, col = regex_end
                    prev_token = "value"
                    prev_ident = ""
                    continue
            i += 1
            col += 1
            prev_token = "punct"
            prev_ident = ""
            continue

        if ch in ("(", "[", "{"):
            delims.append((ch, line, col))
            i += 1
            col += 1
            prev_token = "open"
            prev_ident = ""
            continue
        if ch in (")", "]", "}"):
            if ch == ")" and delims and delims[-1][0] == "\\(":
                delims.pop()
                i += 1
                col += 1
                in_string = True
                continue
            if not has_conditional_pp:
                err = _check_close_delim(delims, ch, line, col)
                if err is not None:
                    return err
            elif delims and delims[-1][0] == _CLOSE_TO_OPEN[ch]:
                delims.pop()
            i += 1
            col += 1
            prev_token = "punct" if ch == "}" else "value"
            prev_ident = ""
            continue

        if ch == "." and not (i + 1 < n and text[i + 1].isdigit()):
            i += 1
            col += 1
            prev_token = "dot"
            prev_ident = ""
            continue

        if ch == "`":
            end_idx = text.find("`", i + 1)
            nl_idx = text.find("\n", i + 1)
            if end_idx != -1 and (nl_idx == -1 or end_idx < nl_idx):
                col += end_idx + 1 - i
                i = end_idx + 1
                prev_token = "value"
                prev_ident = ""
                continue

        if ch.isalpha() or ch == "_":
            start = i
            i += 1
            col += 1
            while i < n and (text[i].isalnum() or text[i] == "_"):
                i += 1
                col += 1
            ident = text[start:i]
            if prev_token != "dot" and ident in _SWIFT_REGEX_PRECEDING_KEYWORDS:
                prev_token = "keyword"
            else:
                prev_token = "value"
            prev_ident = ident
            continue

        if ch.isdigit():
            i += 1
            col += 1
            while i < n and (text[i].isalnum() or text[i] in ("_", ".")):
                i += 1
                col += 1
            prev_token = "value"
            prev_ident = ""
            continue

        if ch == "!":
            if i + 1 < n and text[i + 1] == "=":
                i += 2
                col += 2
                prev_token = "punct"
                prev_ident = ""
                continue
            i += 1
            col += 1
            if prev_token != "value":
                prev_token = "punct"
            prev_ident = ""
            continue

        i += 1
        col += 1
        prev_token = "punct"
        prev_ident = ""

    if has_conditional_pp:
        return None
    if in_string and str_stack:
        _, _, sl, sc = str_stack[-1]
        return _LexFailure("unclosed string literal", sl, sc)
    if delims:
        top, ol, oc = delims[-1]
        if top == "\\(":
            return _LexFailure("unclosed string interpolation '\\('", ol, oc)
        return _LexFailure(f"unclosed '{top}'", ol, oc)
    return None


# ---- C# Lexer ----


def _lex_csharp(text: str) -> _LexFailure | None:
    n = len(text)
    has_conditional_pp = _RE_CSHARP_CONDITIONAL_PP.search(text) is not None
    i = 0
    line = 1
    col = 1
    at_line_start = True

    delims: list[tuple[str, int, int]] = []
    # Active C# strings: (kind, quote_count, dollar_count, start_line, start_col)
    # kind in {"normal", "verbatim", "raw"}
    str_stack: list[tuple[str, int, int, int, int]] = []
    # Track pending '?' ternary inside interpolation so ':' format specifiers skip cleanly.
    interp_ternary_depth: list[int] = []
    in_string = False

    while i < n:
        if in_string:
            kind, qcount, dcount, sl, sc = str_stack[-1]
            ch = text[i]
            if kind == "raw":
                if ch == '"':
                    q_end = i
                    while q_end < n and text[q_end] == '"':
                        q_end += 1
                    if q_end - i >= qcount:
                        col += q_end - i
                        i = q_end
                        str_stack.pop()
                        in_string = False
                        continue
                    col += q_end - i
                    i = q_end
                    continue
                if dcount > 0 and ch == "{":
                    b_end = i
                    while b_end < n and text[b_end] == "{":
                        b_end += 1
                    if b_end - i >= dcount:
                        delims.append((f"cs_raw_{dcount}", line, col))
                        interp_ternary_depth.append(0)
                        col += b_end - i
                        i = b_end
                        in_string = False
                        continue
                    col += b_end - i
                    i = b_end
                    continue
                i += 1
                if ch == "\n":
                    line += 1
                    col = 1
                else:
                    col += 1
                continue

            if kind == "verbatim":
                if ch == '"':
                    if i + 1 < n and text[i + 1] == '"':
                        i += 2
                        col += 2
                        continue
                    i += 1
                    col += 1
                    str_stack.pop()
                    in_string = False
                    continue
                if dcount > 0 and ch == "{":
                    if i + 1 < n and text[i + 1] == "{":
                        i += 2
                        col += 2
                        continue
                    delims.append(("cs_interp", line, col))
                    interp_ternary_depth.append(0)
                    i += 1
                    col += 1
                    in_string = False
                    continue
                if dcount > 0 and ch == "}" and i + 1 < n and text[i + 1] == "}":
                    i += 2
                    col += 2
                    continue
                i += 1
                if ch == "\n":
                    line += 1
                    col = 1
                else:
                    col += 1
                continue

            # Regular or interpolated $"..." string
            if ch == "\\":
                if i + 1 < n:
                    esc = text[i + 1]
                    i += 2
                    if esc == "\n":
                        if not has_conditional_pp:
                            return _LexFailure("unclosed string literal", sl, sc)
                        str_stack.pop()
                        in_string = False
                        line += 1
                        col = 1
                        continue
                    col += 2
                    continue
                break
            if ch == '"':
                i += 1
                col += 1
                str_stack.pop()
                in_string = False
                continue
            if dcount > 0 and ch == "{":
                if i + 1 < n and text[i + 1] == "{":
                    i += 2
                    col += 2
                    continue
                delims.append(("cs_interp", line, col))
                interp_ternary_depth.append(0)
                i += 1
                col += 1
                in_string = False
                continue
            if dcount > 0 and ch == "}" and i + 1 < n and text[i + 1] == "}":
                i += 2
                col += 2
                continue
            if ch == "\n":
                if not has_conditional_pp:
                    return _LexFailure("unclosed string literal", sl, sc)
                str_stack.pop()
                in_string = False
                i += 1
                line += 1
                col = 1
                continue
            i += 1
            col += 1
            continue

        ch = text[i]
        if at_line_start and ch in (" ", "\t"):
            i += 1
            col += 1
            continue
        if at_line_start and ch == "#":
            j = i + 1
            while j < n and text[j] in (" ", "\t"):
                j += 1
            d_start = j
            while j < n and text[j].isalpha():
                j += 1
            directive = text[d_start:j]
            if directive in {"region", "endregion", "error", "warning", "pragma"}:
                i, line, col = _skip_line_comment(text, j, n, line, col + (j - i))
                at_line_start = False
                continue
            at_line_start = False
            i += 1
            col += 1
            continue

        if ch == "\n":
            i += 1
            line += 1
            col = 1
            at_line_start = True
            continue
        if ch != "\r":
            at_line_start = False

        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i, line, col = _skip_line_comment(text, i + 2, n, line, col + 2)
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i, line, col, err = _skip_block_comment(text, i, n, line, col, nested=False)
            if err is not None:
                return err
            continue

        # Detect C# string prefixes: $, $$, @, $@, @$, or raw """...""".
        if ch in ("$", "@", '"'):
            j = i
            dollars = 0
            verbatim = False
            while j < n and text[j] == "$":
                dollars += 1
                j += 1
            if j < n and text[j] == "@":
                verbatim = True
                j += 1
            elif dollars == 0 and ch == "@":
                verbatim = True
                j += 1
                while j < n and text[j] == "$":
                    dollars += 1
                    j += 1
            if j < n and text[j] == '"':
                q_end = j
                while q_end < n and text[q_end] == '"':
                    q_end += 1
                qcount = q_end - j
                if not verbatim and qcount >= 3:
                    str_stack.append(("raw", qcount, dollars, line, col))
                    col += q_end - i
                    i = q_end
                    in_string = True
                    continue
                kind = "verbatim" if verbatim else "normal"
                str_stack.append((kind, 1, dollars, line, col))
                col += (j + 1) - i
                i = j + 1
                in_string = True
                continue
            # Not a string literal (e.g. @class verbatim identifier)
            i += 1
            col += 1
            continue

        if ch == "'":
            i, line, col, err = _skip_quoted_string(
                text, i, n, line, col, "'", label="char literal"
            )
            if err is not None and not has_conditional_pp:
                return err
            continue

        # Track ternary '?' and format specifier ':' directly inside an interpolation.
        if delims and delims[-1][0].startswith("cs_"):
            if ch == "?":
                if i + 1 < n and text[i + 1] in ("?", ".", "["):
                    i += 2
                    col += 2
                    continue
                interp_ternary_depth[-1] += 1
                i += 1
                col += 1
                continue
            if ch == ":":
                if i + 1 < n and text[i + 1] == ":":
                    i += 2
                    col += 2
                    continue
                if interp_ternary_depth[-1] > 0:
                    interp_ternary_depth[-1] -= 1
                    i += 1
                    col += 1
                    continue
                # Format specifier inside interpolation: skip until closing '}' sequence.
                top_kind = delims[-1][0]
                needed = 1 if top_kind == "cs_interp" else int(top_kind.rsplit("_", 1)[1])
                closer = "}" * needed
                end_idx = text.find(closer, i + 1)
                if end_idx == -1:
                    break
                i, line, col = _advance(text, i, end_idx + needed, line, col)
                delims.pop()
                interp_ternary_depth.pop()
                in_string = True
                continue

        if ch in ("(", "[", "{"):
            delims.append((ch, line, col))
            i += 1
            col += 1
            continue
        if ch in (")", "]", "}"):
            if ch == "}" and delims and delims[-1][0].startswith("cs_"):
                top_kind = delims[-1][0]
                needed = 1 if top_kind == "cs_interp" else int(top_kind.rsplit("_", 1)[1])
                if text.startswith("}" * needed, i):
                    delims.pop()
                    interp_ternary_depth.pop()
                    i += needed
                    col += needed
                    in_string = True
                    continue
            if not has_conditional_pp:
                err = _check_close_delim(delims, ch, line, col)
                if err is not None:
                    return err
            elif delims and delims[-1][0] == _CLOSE_TO_OPEN[ch]:
                delims.pop()
            i += 1
            col += 1
            continue

        i += 1
        col += 1

    if has_conditional_pp:
        return None
    if in_string and str_stack:
        _, _, _, sl, sc = str_stack[-1]
        return _LexFailure("unclosed string literal", sl, sc)
    if delims:
        top, ol, oc = delims[-1]
        if top.startswith("cs_"):
            return _LexFailure("unclosed string interpolation '{'", ol, oc)
        return _LexFailure(f"unclosed '{top}'", ol, oc)
    return None


# ---- Zig Lexer ----


def _lex_zig(text: str) -> _LexFailure | None:
    n = len(text)
    i = 0
    line = 1
    col = 1
    delims: list[tuple[str, int, int]] = []
    while i < n:
        ch = text[i]
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i, line, col = _skip_line_comment(text, i + 2, n, line, col + 2)
            continue
        if ch == "\\" and i + 1 < n and text[i + 1] == "\\":
            # Zig multiline string line: extends to end of line with no escapes.
            i, line, col = _skip_line_comment(text, i + 2, n, line, col + 2)
            continue
        if ch in ('"', "'"):
            label = "string literal" if ch == '"' else "char literal"
            i, line, col, err = _skip_quoted_string(text, i, n, line, col, ch, label=label)
            if err is not None:
                return err
            continue
        if ch in ("(", "[", "{"):
            delims.append((ch, line, col))
            i += 1
            col += 1
            continue
        if ch in (")", "]", "}"):
            err = _check_close_delim(delims, ch, line, col)
            if err is not None:
                return err
            i += 1
            col += 1
            continue
        i += 1
        if ch == "\n":
            line += 1
            col = 1
        else:
            col += 1
    return _check_unclosed_delims(delims)


# ---- CSS / SCSS / LESS Lexer ----


def _lex_css(
    text: str, *, allow_line_comments: bool, allow_scss_interp: bool = False
) -> _LexFailure | None:
    n = len(text)
    i = 0
    line = 1
    col = 1
    delims: list[tuple[str, int, int]] = []
    # Active SCSS interpolated strings: (quote, start_line, start_col)
    str_stack: list[tuple[str, int, int]] = []
    in_string = False

    while i < n:
        if in_string:
            quote, sl, sc = str_stack[-1]
            ch = text[i]
            if ch == "\\":
                i += 1
                col += 1
                if i < n:
                    esc = text[i]
                    i += 1
                    if esc == "\n":
                        line += 1
                        col = 1
                    elif esc == "\r" and i < n and text[i] == "\n":
                        i += 1
                        line += 1
                        col = 1
                    else:
                        col += 1
                continue
            if allow_scss_interp and ch == "#" and i + 1 < n and text[i + 1] == "{":
                delims.append(("#{", line, col))
                i += 2
                col += 2
                in_string = False
                continue
            if ch == quote:
                i += 1
                col += 1
                str_stack.pop()
                in_string = False
                continue
            if ch == "\n":
                return _LexFailure("unclosed string literal", sl, sc)
            i += 1
            col += 1
            continue

        ch = text[i]
        if allow_line_comments and ch == "/" and i + 1 < n and text[i + 1] == "/":
            i, line, col = _skip_line_comment(text, i + 2, n, line, col + 2)
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i, line, col, err = _skip_block_comment(text, i, n, line, col, nested=False)
            if err is not None:
                return err
            continue

        # Skip unquoted url(...) so url(https://...) never looks like a // comment.
        if (
            ch in ("u", "U")
            and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] in ("_", "-")))
            and text[i : i + 4].lower() == "url("
        ):
            open_line, open_col = line, col + 3
            j = i + 4
            j_line, j_col = line, col + 4
            while j < n and text[j] in (" ", "\t", "\r", "\n"):
                if text[j] == "\n":
                    j_line += 1
                    j_col = 1
                else:
                    j_col += 1
                j += 1
            if j < n and text[j] not in ('"', "'"):
                # Unquoted URL: scan until unescaped ')'.
                closed = False
                while j < n:
                    uc = text[j]
                    if uc == "\\" and j + 1 < n:
                        j += 2
                        j_col += 2
                        continue
                    if uc == ")":
                        j += 1
                        j_col += 1
                        closed = True
                        break
                    j += 1
                    if uc == "\n":
                        j_line += 1
                        j_col = 1
                    else:
                        j_col += 1
                if not closed:
                    return _LexFailure("unclosed '('", open_line, open_col)
                i, line, col = j, j_line, j_col
                continue
            # Quoted url("..."): let normal delimiter & string scanning handle it.
            delims.append(("(", open_line, open_col))
            i, line, col = j, j_line, j_col
            continue

        if ch in ('"', "'"):
            if allow_scss_interp:
                str_stack.append((ch, line, col))
                i += 1
                col += 1
                in_string = True
                continue
            i, line, col, err = _skip_quoted_string(
                text, i, n, line, col, ch, line_continuation=True
            )
            if err is not None:
                return err
            continue

        if ch in ("(", "[", "{"):
            delims.append((ch, line, col))
            i += 1
            col += 1
            continue
        if ch in (")", "]", "}"):
            if ch == "}" and delims and delims[-1][0] == "#{":
                delims.pop()
                i += 1
                col += 1
                in_string = True
                continue
            err = _check_close_delim(delims, ch, line, col)
            if err is not None:
                return err
            i += 1
            col += 1
            continue

        i += 1
        if ch == "\n":
            line += 1
            col = 1
        else:
            col += 1

    if in_string and str_stack:
        _, sl, sc = str_stack[-1]
        return _LexFailure("unclosed string literal", sl, sc)
    if delims:
        top, ol, oc = delims[-1]
        if top == "#{":
            return _LexFailure("unclosed interpolation '#{'", ol, oc)
        return _LexFailure(f"unclosed '{top}'", ol, oc)
    return None
