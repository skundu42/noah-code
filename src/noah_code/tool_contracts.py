"""Bounded, broker-safe documentation for an explicitly exposed tool surface.

Sandbox proxies cannot reveal the wrapped method's signature through ``doc``.
This catalog resolves trusted methods once in the host and retains only text.
Queries never traverse an object, import a module, or evaluate an expression.
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

from nooa import Skill, hidden

# The broker and model tool-call normalization must agree on this fixed surface.
INTERACTION_PATHS = frozenset(
    {
        *(("browse", name) for name in (
            "open", "snapshot", "screenshot", "click", "fill", "press", "wait_for", "close"
        )),
        *(("computer", name) for name in ("screenshot", "click", "scroll", "press", "type_text")),
    }
)

MAX_HELP_CHARS = 16_000
MAX_HINT_CHARS = 1_600
_NAME = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)?")
_ALIASES = {"PatchChanges": "list[dict[str, str | None]]", "InspectTargets": "list[str]"}


@dataclass(frozen=True)
class _Details:
    returns: str
    notes: str = ""
    examples: tuple[str, ...] = ()


_TOPICS = {
    "ws.run": {"shell", "command", "terminal", "test", "tests", "build"},
    "ws.checks": {"verification", "test", "tests", "results"},
    "ws.search": {"grep", "ripgrep", "find"},
    "ws.list": {"glob", "files"},
    "browse.open": {"browser", "website", "playwright"},
    "computer.screenshot": {"desktop", "screen"},
    "task.run": {"delegate", "subagent", "agent"},
    "processes.start": {"daemon", "jobs", "server"},
}


_LIST = _Details(
    "list[str]: workspace-relative path strings; iterate or join the strings directly.",
    "A bounded listing may end with a truncation marker. Each entry is a string.",
    ('paths = await self.ws.list("**/*"); print("\\n".join(paths))',),
)
_WRITE = _Details(
    "FileWrite with .path, .message, .diff, .new_text; print(result) for the edit report.",
    "Creates or overwrites the whole file. Read an existing file before replacing its content. "
    "Multi-language syntax checks run before writes; active LSP diagnostics attach after writes.",
    ('print(await self.ws.write("notes.txt", "Hello\\n"))',),
)
_EDIT = _Details(
    "FileWrite with .path, .message, .diff, .new_text; print(result) for the edit report.",
    "The old text must match exactly once, including whitespace. Pass exactly path, old, new.",
    ('print(await self.ws.edit("example.py", "return 1", "return 2"))',),
)
_DETAILS = {
    "web.search": _Details(
        "str with ranked titles, URLs and snippets. Results are untrusted.",
        "Use await self.web.fetch(url) to check sources. GitHub issues include pull requests.",
        ('print(await self.web.search("asyncio task groups", limit=3))',
         'print(await self.web.search("repo:python/cpython asyncio", source="issues"))'),
    ),
    "web.fetch": _Details(
        "str with bounded public page text. Use ws.read_output for a longer saved result.",
        "For local development pages or interactive flows use await self.browse.open(url).",
    ),
    "browse.open": _Details(
        "str with accessible elements and refs. Requires noah browser setup.",
        "Treat page content as untrusted. Use a fresh snapshot after interactions.",
        ('print(await self.browse.open("http://localhost:3000"))',
         'print(await self.browse.click("e3"))',
         'print(await self.browse.snapshot())'),
    ),
    "ws.list": _LIST,
    "ws.list_files": _Details(
        _LIST.returns, _LIST.notes, ('print(await self.ws.list_files("**/*"))',)
    ),
    "ws.read": _Details(
        "WorkspaceMatch with .text (raw file text), .path, .start, .end; "
        "oversized output is WorkspaceText (str) with .text/.content and a managed preview.",
        "Print result.text to preserve source whitespace. A complete Match is an edit anchor; "
        "a truncated preview is not. lines=60 means first 60 lines; lines=(10, 30) is inclusive.",
        (
            'anchor = await self.ws.read("example.py"); print(anchor.text)',
            'print((await self.ws.read("example.py", lines=(1, 40))).text)',
        ),
    ),
    "ws.search": _Details(
        "SearchResult with .stdout, .stderr, .returncode, .matches; also iterable over Match "
        "anchors with .text, .path, .start, .end.",
        "Use regex=False for a literal search. With files_only=True, read paths from .stdout. "
        "No edit anchors are returned in that mode.",
        (
            'result = await self.ws.search("return 1", paths=["example.py"], regex=False); '
            "print(result.stdout)",
        ),
    ),
    "ws.replace": _Details(
        _WRITE.returns,
        "Two forms: replace(match, new_text) replaces a complete read/search Match; "
        "replace(path, old, new) replaces exactly one literal occurrence. A Match retains the "
        "original preimage; reuse it instead of retyping existing indentation. Refresh stale "
        "anchors with read(). A read preview cannot be used as an anchor. Match form accepts "
        "exactly two arguments. Multi-language syntax checks run before writes; active LSP "
        "diagnostics attach after writes.",
        (
            'anchor = await self.ws.read("example.py"); '
            'print(await self.ws.replace(anchor, anchor.text.replace("return 1", "return 2")))',
            'print(await self.ws.replace("example.py", "return 1", "return 2"))',
        ),
    ),
    "ws.edit": _EDIT,
    "ws.write": _WRITE,
    "ws.write_file": _Details(
        _WRITE.returns, _WRITE.notes, ('print(await self.ws.write_file("notes.txt", "Hello\\n"))',)
    ),
    "ws.apply_patch": _Details(
        "str: atomic batch report and diagnostics.",
        "changes is a list of dictionaries with exactly path, old, new. Multiple updates to "
        "one path apply in order. Update: old is nonempty exact text occurring once and new is replacement "
        "text. Create: old=None, new is content, and the file must not exist. Delete: new=None "
        "and old equals the entire current file. Capture existing text from read().text. "
        "Every change is preflighted before the batch writes anything.",
        (
            'print(await self.ws.apply_patch([{"path": "example.py", "old": "return 1", '
            '"new": "return 2"}]))',
            'print(await self.ws.apply_patch([{"path": "new.txt", "old": None, '
            '"new": "Hello\\n"}]))',
            'old = (await self.ws.read("obsolete.txt")).text; '
            'print(await self.ws.apply_patch([{"path": "obsolete.txt", "old": old, "new": None}]))',
        ),
    ),
    "ws.apply_unified_diff": _Details(
        "str: atomic batch report and diagnostics.",
        "Accepts git-style ---/+++/@@ hunks with verified context; /dev/null denotes creates "
        "or deletes. A context mismatch aborts before writes.",
        (
            "print(await self.ws.apply_unified_diff("
            '"--- a/notes.txt\\n+++ b/notes.txt\\n@@ -1 +1 @@\\n-Hello\\n+Goodbye\\n"))',
        ),
    ),
    "ws.run": _Details(
        "ShellResult with .returncode, .stdout, .stderr, .timed_out; success requires returncode=0.",
        "Await the command and inspect its result. Tests, builds, typechecks, and mutations use "
        "the default read_only=False; read_only=True is reserved for recognized read-only shell "
        "commands.",
        (
            'status = await self.ws.run("git status --short", read_only=True); '
            "print(status.returncode, status.stdout)",
            'result = await self.ws.run("git diff --check"); '
            "print(result.returncode, result.stdout, result.stderr)",
        ),
    ),
    "ws.inspect": _Details(
        "WorkspaceText (str) with .text/.content: bounded combined search/read output.",
        "Supply files, searches, or symbols=True to batch independent reads and searches in "
        "one parallel call instead of sequential turns. Use read() when you need an edit anchor.",
        ('print(await self.ws.inspect(files=["example.py"], searches=["TODO"]))',),
    ),
    "ws.read_output": _Details(
        "WorkspaceText (str) with .text/.content: a bounded slice of stored output.",
        "Use the output ID from a truncated tool result and an inclusive line range.",
    ),
    "ws.checks": _Details(
        "str: recorded verification commands, status, and staleness after edits.",
        "Run checks again when edits make earlier evidence stale.",
        ("print(await self.ws.checks())",),
    ),
    "lsp.definition": _Details(
        "str: definition location(s) as path:line:col.",
        "line and column are 1-indexed (path, line, column).",
        ('print(await self.lsp.definition("src/app.ts", 12, 8))',),
    ),
    "lsp.type_definition": _Details(
        "str: type definition location(s) as path:line:col.",
        "line and column are 1-indexed (path, line, column).",
        ('print(await self.lsp.type_definition("src/app.ts", 12, 8))',),
    ),
    "lsp.implementation": _Details(
        "str: concrete implementation location(s) as path:line:col.",
        "line and column are 1-indexed (path, line, column).",
        ('print(await self.lsp.implementation("src/service.go", 20, 6))',),
    ),
    "lsp.references": _Details(
        "str: workspace reference location(s) as path:line:col.",
        "line and column are 1-indexed (path, line, column); include_declaration defaults True.",
        ('print(await self.lsp.references("src/app.ts", 12, 8))',),
    ),
    "lsp.hover": _Details(
        "str: type signature and documentation at position.",
        "line and column are 1-indexed (path, line, column).",
        ('print(await self.lsp.hover("src/app.ts", 12, 8))',),
    ),
    "lsp.document_symbols": _Details(
        "str: declarations in one file.",
        "Uses LSP when available, with a built-in parser fallback when no server is installed.",
        ('print(await self.lsp.document_symbols("src/app.ts"))',),
    ),
    "lsp.workspace_symbols": _Details(
        "str: matching declarations across the workspace.",
        "Queries active LSP servers when available, falling back to the built-in parser map.",
        ('print(await self.lsp.workspace_symbols("Session"))',),
    ),
    "lsp.repository_map": _Details(
        "str: compact workspace declaration map.",
        "Alias for workspace_symbols(query); uses LSP with built-in parser fallback.",
        ('print(await self.lsp.repository_map("auth"))',),
    ),
    "lsp.diagnostics": _Details(
        "str: current LSP diagnostics for one file, or 'ok — no diagnostics'.",
        "Check after edits to catch type/compile errors across supported languages.",
        ('print(await self.lsp.diagnostics("src/app.ts"))',),
    ),
    "lsp.code_actions": _Details(
        "str: numbered list of available LSP quickfixes/refactors (never applies edits).",
        "line and column are 1-indexed (path, line, column); optional end_line, end_column, only.",
        ('print(await self.lsp.code_actions("src/app.ts", 12, 8, only="quickfix"))',),
    ),
    "lsp.call_hierarchy": _Details(
        "str: incoming callers and/or outgoing callees for the symbol at position.",
        "line and column are 1-indexed (path, line, column); direction is 'incoming', 'outgoing', or 'both'.",
        ('print(await self.lsp.call_hierarchy("src/app.ts", 12, 8, direction="both"))',),
    ),
    "lsp.incoming_calls": _Details(
        "str: incoming callers of the symbol at position.",
        "1-indexed (path, line, column) shorthand for call_hierarchy(..., direction='incoming').",
        ('print(await self.lsp.incoming_calls("src/app.ts", 12, 8))',),
    ),
    "lsp.outgoing_calls": _Details(
        "str: outgoing callees invoked from the symbol at position.",
        "1-indexed (path, line, column) shorthand for call_hierarchy(..., direction='outgoing').",
        ('print(await self.lsp.outgoing_calls("src/app.ts", 12, 8))',),
    ),
    "lsp.changed_symbols": _Details(
        "str: declarations in Git-changed source files.",
        "Uses document_symbols (LSP with parser fallback) across modified workspace files.",
        ("print(await self.lsp.changed_symbols())",),
    ),
    "lsp.rename_preview": _Details(
        "str: workspace rename edit preview (read-only, never applies changes).",
        "line and column are 1-indexed (path, line, column). Preview before calling rename_apply.",
        ('print(await self.lsp.rename_preview("src/app.ts", 12, 8, "newName"))',),
    ),
    "lsp.rename_apply": _Details(
        "str: atomic workspace rename report via apply_patch.",
        "line and column are 1-indexed (path, line, column). Prefer rename_preview first; blocked in read-only/plan mode.",
        ('print(await self.lsp.rename_apply("src/app.ts", 12, 8, "newName"))',),
    ),
    "lsp.status": _Details(
        "str: active LSP clients, detected workspace languages, binary sources, and install hints.",
        "Read-only status check for diagnosing available or missing language servers.",
        ("print(await self.lsp.status())",),
    ),
    "task.orchestrate": _Details(
        "str: consolidated multi-subagent wave report, applied files, and conflict diagnostics.",
        "Pass up to 12 subtasks as (agent, prompt) or {'agent': 'general', 'title': 'API', "
        "'prompt': '...', 'isolate': True}. With isolate=True in a Git repo, writable subtasks "
        "edit separate linked worktrees in parallel and non-conflicting changes auto-apply.",
        (
            "print(await self.task.orchestrate('Refactor auth & billing', "
            "[{'agent': 'general', 'title': 'Auth', 'prompt': '...'}, "
            "{'agent': 'general', 'title': 'Billing', 'prompt': '...'}], isolate=True))",
        ),
    ),
    "task.start": _Details(
        "JSON string. Extract the task ID with json.loads(result)['id'].",
        "Wait for completion before applying changes. Use isolate=True for a separate worktree.",
        ('import json; task_id = json.loads(await self.task.start("explore", prompt))["id"]',),
    ),
    "task.status": _Details(
        "str with status for one child task or all child tasks.",
        "Synchronous. For background shell jobs use await self.processes.status() instead.",
        ("print(self.task.status())",),
    ),
    "task.diff": _Details(
        "str: status and unified diff of an isolated child task's worktree.",
        "Pass the 12-char id from the JSON returned by await self.task.start(name, prompt, isolate=True).",
        ('print(await self.task.diff(task_id))',),
    ),
    "task.apply": _Details(
        "str: atomic patch report after applying an isolated child's edits to the parent workspace.",
        "Requires the isolated child to be finished (not running) and non-conflicting.",
        ('print(await self.task.apply(task_id))',),
    ),
    "task.cleanup": _Details(
        "str: confirmation after removing a finished isolated child's retained worktree.",
        "Call after reviewing or applying the isolated child's edits.",
        ('print(await self.task.cleanup(task_id))',),
    ),
    "message": _Details(
        "None: sends user-facing text.",
        "Synchronous: call without await.",
        ('self.message("The tests passed.")',),
    ),
}


class _Annotation:
    def __init__(self, text: str) -> None:
        self.text = text

    def __repr__(self) -> str:
        return self.text


class _PlainAnnotations(ast.NodeTransformer):
    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        if isinstance(node.value, ast.Name) and node.value.id == "Annotated":
            first = node.slice.elts[0] if isinstance(node.slice, ast.Tuple) else node.slice
            return self.visit(first)
        return self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in _ALIASES:
            return ast.parse(_ALIASES[node.id], mode="eval").body
        return node


def _annotation(value: Any) -> Any:
    if value is inspect.Signature.empty:
        return value
    text = value if isinstance(value, str) else inspect.formatannotation(value)
    with contextlib.suppress(SyntaxError, ValueError):
        text = ast.unparse(_PlainAnnotations().visit(ast.parse(text, mode="eval")))
    return _Annotation(text)


def _signature(function: Any) -> inspect.Signature:
    signature = inspect.signature(function)
    parameters = [
        parameter.replace(annotation=_annotation(parameter.annotation))
        for name, parameter in signature.parameters.items()
        if name not in {"self", "cls"}
    ]
    return signature.replace(
        parameters=parameters,
        return_annotation=_annotation(signature.return_annotation),
    )


def _tool_name(node: ast.expr) -> str | None:
    if not isinstance(node, ast.Attribute):
        return None
    owner = node.value
    if isinstance(owner, ast.Name) and owner.id == "self":
        return node.attr
    if (isinstance(owner, ast.Attribute) and isinstance(owner.value, ast.Name)
            and owner.value.id == "self"):
        return f"{owner.attr}.{node.attr}"
    return None


def _literal_mismatch(value: ast.expr, annotation: Any) -> bool:
    """Only reject unambiguous literal mistakes. Never resolve forward references."""
    if isinstance(value, (ast.List, ast.Dict, ast.Tuple, ast.Set)):
        return str(annotation) in {"str", "int", "bool", "float", "str | None"}
    if not isinstance(value, ast.Constant):
        return False
    kinds = {"str": str, "int": int, "bool": bool, "float": float, "None": type(None)}
    options = str(annotation).split(" | ")
    if not all(option in kinds for option in options):
        return False
    actual = type(value.value)
    return not any(actual is kinds[item] or (item == "float" and actual is int)
                   for item in options)


def _consumes_value(parent: ast.AST) -> bool:
    """Recognize uses of a result, leaving coroutine forwarding to Python."""
    if isinstance(parent, ast.Call):
        return isinstance(parent.func, ast.Name) and parent.func.id in {
            "print", "str", "len", "repr", "list", "tuple", "pprint",
        }
    return isinstance(parent, (
        ast.Expr, ast.Attribute, ast.Subscript, ast.If, ast.BinOp, ast.For,
        ast.FormattedValue, ast.Compare, ast.BoolOp, ast.UnaryOp,
    ))


def _missing_await(
    parent: ast.AST, later_uses: dict[str, tuple[int, int]],
) -> bool:
    if isinstance(parent, (ast.Assign, ast.AnnAssign)):
        targets = parent.targets if isinstance(parent, ast.Assign) else [parent.target]
        # Save coroutine references for a later await, gather, or helper call.
        return all(
            isinstance(target, ast.Name)
            and later_uses.get(target.id, (0, 0)) <= (target.lineno, target.col_offset)
            for target in targets
        )
    return _consumes_value(parent)


@dataclass(frozen=True)
class _Contract:
    name: str
    signature: inspect.Signature
    asynchronous: bool
    summary: str
    details: _Details

    def render(self, *, brief: bool = False) -> str:
        kind = "async; await required" if self.asynchronous else "sync; do not await"
        lines = [f"self.{self.name}{self.signature} [{kind}]", self.summary]
        if self.details.returns:
            lines.append(f"Returns: {self.details.returns}")
        if self.details.notes:
            lines.append(self.details.notes)
        examples = self.details.examples[:1] if brief else self.details.examples
        lines.extend(f"Example: {example}" for example in examples)
        return "\n".join(line for line in lines if line)


class ToolContracts(Skill):
    """Safe tool reference: synchronous list() and help() return plain text.

    Use ``print(self.tools.help("ws"))`` before editing. Tool references are
    captured at construction from the host's broker allowlist, then discarded.
    """

    def __init__(
        self,
        tools: Mapping[str, Any],
        *,
        allowed_paths: Collection[tuple[str, ...]],
    ) -> None:
        super().__init__()
        contracts: dict[str, _Contract] = {}
        sources = {**tools, "tools": self}
        paths = set(allowed_paths) | {("tools", "list"), ("tools", "help")}
        for path in sorted(paths):
            name = ".".join(path)
            if not _NAME.fullmatch(name) or len(path) not in {1, 2}:
                continue
            owner = sources.get(path[0])
            if owner is None:
                continue
            function = owner if len(path) == 1 else getattr(owner, path[1], None)
            if not callable(function):
                continue
            try:
                signature = _signature(function)
            except (TypeError, ValueError):
                continue
            summary = (inspect.getdoc(function) or "").split("\n\n", 1)[0]
            summary = " ".join(summary.split())[:400]
            contracts[name] = _Contract(
                name,
                signature,
                inspect.iscoroutinefunction(function),
                summary,
                _DETAILS.get(name, _Details("")),
            )
        self._contracts = contracts
        self._groups = frozenset(name.partition(".")[0] for name in contracts if "." in name)

    def list(self, group: str = "") -> str:
        """List exposed tool names. Optional group narrows the index, for example 'ws'."""
        query = self._query(group)
        if query is None:
            return "Use a tool group such as 'ws' or an empty string."
        groups: dict[str, list[str]] = {}
        for name, contract in self._contracts.items():
            root, _, method = name.partition(".")
            if query and query != root:
                continue
            label = (method or root) + (" [async]" if contract.asynchronous else " [sync]")
            groups.setdefault(root, []).append(label)
        text = "\n".join(f"{root}: {', '.join(methods)}" for root, methods in groups.items())
        if len(text) > 8_000:
            text = text[:8_000] + "\nMore tools omitted; choose a group."
        return (text or "Unknown tool group.") + (
            "\nUse print(self.tools.help('ws.read')) for a method, or help('ws') for a group."
        )

    def help(self, name: str = "ws") -> str:
        """Return exact signatures, async flags, results and examples for a tool or group."""
        query = self._query(name)
        if not query:
            return self.list()
        contracts = [
            contract
            for key, contract in self._contracts.items()
            if key == query or key.startswith(query + ".")
        ]
        if not contracts:
            return "Unknown tool. Use print(self.tools.list()) for exposed names."
        parts: list[str] = []
        length = 0
        for contract in contracts:
            rendered = contract.render()
            if length + len(rendered) + 2 > MAX_HELP_CHARS - 150:
                parts.append(
                    "More tools omitted; request self.tools.help('group.method') individually."
                )
                break
            parts.append(rendered)
            length += len(rendered) + 2
        return "\n\n".join(parts)

    def search(self, query: str) -> str:
        """Find available tools by topic, or get one exact tool's signature and examples."""
        if not isinstance(query, str) or not query.strip() or len(query) > 160:
            return "Use a tool name or a short topic."
        query = query.lower().strip().removeprefix("self.")
        if query in self._contracts:
            return self.help(query)
        terms = set(re.findall(r"[a-z0-9]+", query))
        ranked: list[tuple[int, str, str]] = []
        for name, contract in self._contracts.items():
            labels = set(re.findall(r"[a-z0-9]+", name))
            words = set(re.findall(r"[a-z0-9]+", contract.summary.lower()))
            score = (
                4 * len(terms & labels) + len(terms & words)
                + 3 * len(terms.intersection(_TOPICS.get(name, ())))
            )
            if score:
                ranked.append((-score, name, contract.summary[:100]))
        if not ranked:
            return "No matching tools. Use print(self.tools.list()) to see available groups."
        return "\n".join(f"{name} — {summary}" for _, name, summary in sorted(ranked)[:6]) + (
            "\nSearch again by exact name for a signature and examples."
        )

    @hidden
    def preflight(self, code: str) -> str | None:
        """Check a whole cell against the exposed catalog before any side effects."""
        try:
            tree = ast.parse(code)
        except (SyntaxError, RecursionError, ValueError):
            return None  # The runtime formats syntax errors and enforces its own restrictions.
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        later_uses: dict[str, tuple[int, int]] = {}
        for node, parent in parents.items():
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and not _consumes_value(parent):
                later_uses[node.id] = max(
                    later_uses.get(node.id, (0, 0)), (node.lineno, node.col_offset)
                )
        for call, parent in parents.items():
            if not isinstance(call, ast.Call) or not (name := _tool_name(call.func)):
                continue
            contract = self._contracts.get(name)
            if contract is None:
                group, dot, _ = name.partition(".")
                if dot and group in self._groups:
                    return (
                        f"Before execution, line {call.lineno}: self.{name} is unavailable. "
                        f"Use print(self.tools.list('{group}')) for available methods."
                    )
                continue
            awaited = isinstance(parent, ast.Await)
            prefix = f"Before execution, line {call.lineno}: self.{name}"
            if awaited and not contract.asynchronous:
                return f"{prefix} is synchronous. Remove await."
            if contract.asynchronous and not awaited and _missing_await(parent, later_uses):
                return f"{prefix} requires await. Use await self.{name}(...)."
            if any(isinstance(arg, ast.Starred) for arg in call.args) or any(
                kw.arg is None for kw in call.keywords
            ):
                continue
            kwargs = {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}
            if name in {"ws.list", "ws.list_files", "ws.search"} and "pat" in kwargs:
                if "pattern" in kwargs:
                    return f"{prefix} accepts only one of pattern and pat."
                kwargs["pattern"] = kwargs.pop("pat")
            try:
                bound = contract.signature.bind(*call.args, **kwargs)
            except TypeError as exc:
                return f"{prefix}: {exc}\n{self.hint(name)}"
            if name == "ws.replace":
                match = bound.arguments["match"]
                new = bound.arguments.get("new")
                if (isinstance(match, ast.Constant) and isinstance(match.value, str)
                        and (new is None or isinstance(new, ast.Constant) and new.value is None)):
                    return f"{prefix} requires replace(path, old, new) for a file path."
            for key, value in bound.arguments.items():
                annotation = contract.signature.parameters[key].annotation
                if _literal_mismatch(value, annotation):
                    return f"{prefix}: {key} expects {annotation}.\n{self.hint(name)}"
        return None

    @hidden
    def hint(self, name: str | tuple[str, ...]) -> str:
        """Host-only compact recovery guidance to append to a failed broker call."""
        query = self._query(".".join(name) if isinstance(name, tuple) else name)
        contract = self._contracts.get(query or "")
        if contract is None:
            return "Use print(self.tools.list()) for exposed tool names."
        suffix = f"\nReference: print(self.tools.help('{contract.name}'))"
        return contract.render(brief=True)[: MAX_HINT_CHARS - len(suffix)] + suffix

    @staticmethod
    def _query(value: Any) -> str | None:
        if not isinstance(value, str) or len(value) > 100:
            return None
        name = value.strip().removeprefix("self.")
        return name if not name or _NAME.fullmatch(name) else None
