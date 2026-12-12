"""Deterministic allow/ask/deny permission engine."""

from __future__ import annotations

import fnmatch
import re
import shlex
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Literal

from noah_code.config import PermissionRule

PermissionAction = Literal["allow", "ask", "deny"]


class PermissionCategory(StrEnum):
    READ = "read"
    EDIT = "edit"
    BASH = "bash"
    EXTERNAL_DIRECTORY = "external_directory"
    TASK = "task"
    SKILL = "skill"
    MCP = "mcp"
    LSP = "lsp"
    COMPUTER = "computer"
    ANTIGRAVITY = "antigravity"
    WEBFETCH = "webfetch"
    WEBSEARCH = "websearch"
    QUESTION = "question"
    GITHUB = "github"


# Patterns that are always denied regardless of mode / auto.
_ALWAYS_DENY_BASH = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\brm\s+(-[^\s]*\s+)*-?[rR]?[fF]?[rR]?[fF]?\s+(/|\.|~|\*)",
        r"\brm\s+.*\s+(-[^\s]*r|-rf|-fr)\b",
        # Per-alternative boundaries: a single trailing \b after the group is
        # unsatisfiable for branches ending in non-word characters ("/dev/sd"),
        # which silently turned those denies into dead patterns. ``dd`` with
        # ordinary files stays on the elevated-risk ask floor below; only
        # device targets are hard-denied.
        r"\bmkfs\b|/dev/sd|/dev/disk|\bshred\b|\bwipefs\b",
        r":\(\)\s*\{\s*:\|:\s*&\s*\}\s*;:",  # fork bomb
        r"\bgit\s+push\b",
        r"\bgit\s+clean\b",
        r"\bgit\s+reset\s+--hard\b",
        r"\bgh\s+pr\s+(create|checkout|merge|close|ready|review)\b",
        r"\bgit\s+filter-branch\b",
        r"\bexport\s+-p\b",
        r"\bcat\s+.*\.pem\b",
        r"\bcat\s+.*id_rsa\b",
        r"\bchmod\s+-R\s+777\b",
        r"\bcurl\b.*\|\s*(ba)?sh\b",
        r"\bwget\b.*\|\s*(ba)?sh\b",
        r"\bsudo\b",
        r"\bchmod\b.+\s+/",
        r"\bchown\b.+\s+/",
    )
)

# Mutating patterns that always require ask (even if a broad allow matched earlier
# via auto) unless already an explicit session allow - handled by forcing ask
# when compound/uncertain; these bump deny-adjacent risk to ask minimum.
_ALWAYS_ASK_BASH = (
    re.compile(r"\brm\b"),
    re.compile(r"\bmv\b"),
    re.compile(r"\bdd\b"),
    re.compile(r"\bchmod\b"),
    re.compile(r"\bchown\b"),
    re.compile(r"\bkill\b"),
    re.compile(r"\bpkill\b"),
    re.compile(r"\bdocker\s+(rm|rmi|system\s+prune)\b"),
    re.compile(r"\bnpm\s+(publish|unpublish)\b"),
    re.compile(r"\bpip\s+install\b"),
    re.compile(r"\buv\s+pip\s+install\b"),
    re.compile(r"\bcurl\b"),
    re.compile(r"\bwget\b"),
    re.compile(r"\bfind\b[^|;&]*\s+-(?:delete|execdir|exec)\b"),
)

_MUTATING_GIT = re.compile(
    r"\bgit\s+(commit|add|push|pull|fetch|rebase|merge|reset|clean|checkout|stash|tag|remote)\b"
)
# Stream-discard redirections to /dev/null. These sink bytes harmlessly and are
# treated as read-only: models routinely append "2>/dev/null" to silence noise
# on otherwise read-only commands, and rejecting them blocked entire pipelines.
# Only a redirection to a REAL file (< n, > out, >> log) is mutating.
_DEVNULL_REDIRECT = re.compile(r"(?:\d|&)?[<>]{1,2}\s*/dev/null(?![\w/])")
_READ_ONLY_PROGRAMS = frozenset(
    {
        "grep",
        "egrep",
        "fgrep",
        "find",
        "ls",
        "pwd",
        "head",
        "tail",
        "wc",
        "stat",
        "test",
        "cut",
        "tr",
        "tac",
        "column",
    }
)
# Only the small text-filter forms below are recognized; other flags and
# programs require approval instead of attempting to parse embedded languages.
_READ_ONLY_FILTER_FLAGS = {
    "sort": re.compile(r"-[bcdfghinMrRsuVz]+"),
    "uniq": re.compile(r"-[cdui]+"),
    "file": re.compile(r"-[biL]+"),
}
_SED_PRINT = re.compile(r"(?:(?:[1-9][0-9]*|\$)(?:,(?:[1-9][0-9]*|\$))?)?p")
_READ_ONLY_GIT_SUBCOMMANDS = frozenset({"branch", "diff", "log", "rev-parse", "show", "status"})
_GIT_READ_UNSAFE_FLAGS = frozenset({"--ext-diff", "--output", "--textconv"})
_GIT_PATCH_SUBCOMMANDS = frozenset({"diff", "log", "show"})
# Flags that replace the patch body with a non-patch summary, so the command
# can no longer dump committed file contents.
_GIT_NON_PATCH_OUTPUT_FLAGS = frozenset(
    {
        "--dirstat",
        "--exit-code",
        "--format",
        "--name-only",
        "--name-status",
        "--no-patch",
        "--numstat",
        "--oneline",
        "--pretty",
        "--quiet",
        "--raw",
        "--shortlog",
        "--shortstat",
        "--stat",
        "--summary",
    }
)
_GIT_BRANCH_MUTATING_LONG_FLAGS = frozenset(
    {
        "--copy",
        "--create-reflog",
        "--delete",
        "--edit-description",
        "--force",
        "--move",
        "--no-track",
        "--recurse-submodules",
        "--set-upstream-to",
        "--track",
        "--unset-upstream",
    }
)
_GIT_BRANCH_LIST_LONG_FLAGS = frozenset(
    {
        "--abbrev",
        "--all",
        "--color",
        "--column",
        "--contains",
        "--format",
        "--ignore-case",
        "--list",
        "--merged",
        "--no-color",
        "--no-column",
        "--no-contains",
        "--no-merged",
        "--omit-empty",
        "--points-at",
        "--quiet",
        "--remotes",
        "--show-current",
        "--sort",
        "--verbose",
    }
)
_GIT_BRANCH_LIST_ACTION_LONG_FLAGS = frozenset(
    {
        "--all",
        "--contains",
        "--list",
        "--merged",
        "--no-contains",
        "--no-merged",
        "--points-at",
        "--remotes",
        "--show-current",
    }
)
_GIT_BRANCH_VALUE_LONG_FLAGS = frozenset({"--format", "--sort"})
_GIT_BRANCH_MUTATING_SHORT_FLAGS = frozenset("dDmMcCftu")
_GIT_BRANCH_LIST_SHORT_FLAGS = frozenset("ailrvq")
_GIT_BRANCH_LIST_ACTION_SHORT_FLAGS = frozenset("alr")
_RG_UNSAFE_LONG_FLAGS = frozenset({"--hostname-bin", "--pre", "--search-zip"})
_FIND_MUTATING_FLAGS = frozenset(
    {
        "-delete",
        "-exec",
        "-execdir",
        "-ok",
        "-okdir",
        "-fls",
        "-fprint",
        "-fprint0",
        "-fprintf",
    }
)

_SECRET_BASENAMES = {
    ".env",
    ".env.local",
    ".env.production",
    ".env.development",
    ".envrc",
    ".mcp.json",
    ".netrc",
    ".npmrc",
    ".pgpass",
    ".pypirc",
    "auth.json",
    "credentials",
    "credentials.json",
    "service-account.json",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
}
_SECRET_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".jks", ".keystore")
_SECRET_ALLOW = {".env.example", ".env.sample", ".env.template"}
# Credential stores whose file names are too generic to deny on their own,
# matched as (directory name, file name) on the final two path components.
_SECRET_DIR_FILES = {
    (".docker", "config.json"),
    (".kube", "config"),
    (".noah-code", "mcp.json"),
    ("noah-code", "mcp.json"),
}
_GLOB_META = frozenset("*?[")
_DOT_SECRET_GLOB_PROBES = (
    ".env",
    ".env.local",
    ".env.production",
    ".env.secret",
    ".git",
)
_BASENAME_SECRET_GLOB_PROBES = tuple(sorted(_SECRET_BASENAMES))
_SUFFIX_SECRET_GLOB_PROBES = tuple(f"private{suf}" for suf in _SECRET_SUFFIXES)


@dataclass(frozen=True)
class PermissionDecision:
    category: str
    target: str
    action: PermissionAction
    matching_rule: PermissionRule | None
    reason: str
    remember_pattern: str
    tool: str = ""
    # True when the elevated-risk floor downgraded this decision to ask. Hosts
    # reject such decisions outright in non-interactive --auto mode.
    elevated_floor: bool = False

    @property
    def allowed(self) -> bool:
        return self.action == "allow"

    @property
    def denied(self) -> bool:
        return self.action == "deny"


def is_secret_path(path: str | Path) -> bool:
    # Case-insensitive by design: default macOS/Windows filesystems are
    # case-insensitive, so CERT.PEM is the same file as cert.pem there, and on
    # case-sensitive filesystems a false positive only costs one approval.
    p = Path(path)
    name = p.name.lower()
    if name in _SECRET_ALLOW:
        return False
    if name in _SECRET_BASENAMES:
        return True
    if name.startswith(".env."):
        return True
    if any(name.endswith(suf) for suf in _SECRET_SUFFIXES):
        return True
    if "id_rsa" in name or "id_ed25519" in name:
        return True
    parts = tuple(part.lower() for part in p.parts)
    if ".git" in parts:
        return True
    if len(parts) >= 2 and (parts[-2], parts[-1]) in _SECRET_DIR_FILES:
        return True
    return name.endswith(".db") and "noah-code" in str(p).lower()


def _match_rule(rule: PermissionRule, category: str, target: str) -> bool:
    cat_ok = rule.category in {"*", category}
    if not cat_ok:
        return False
    return fnmatch.fnmatch(target, rule.pattern)


class PermissionEngine:
    """Ordered wildcard rules; last matching rule wins."""

    def __init__(
        self,
        rules: list[PermissionRule] | None = None,
        *,
        mode: Literal["build", "plan"] = "build",
        auto_approve: bool = False,
        yolo: bool = False,
    ) -> None:
        self.rules: list[PermissionRule] = list(rules or [])
        self.mode = mode
        self.auto_approve = auto_approve
        self.yolo = yolo
        self._session_rules: list[PermissionRule] = []

    def add_session_rule(self, rule: PermissionRule) -> None:
        self._session_rules.append(rule)

    def snapshot_session_rules(self) -> list[dict]:
        return [r.model_dump() for r in self._session_rules]

    def load_session_rules(self, raw: list[dict] | None) -> None:
        self._session_rules = [PermissionRule.model_validate(r) for r in (raw or [])]

    def decide(self, category: str, target: str, *, tool: str = "") -> PermissionDecision:
        decision = self._decide(category, target)
        return replace(decision, tool=tool) if tool else decision

    def _decide(self, category: str, target: str) -> PermissionDecision:
        if category in {PermissionCategory.COMPUTER, PermissionCategory.ANTIGRAVITY}:
            # Actions outside the native tool broker must never inherit
            # automatic approval, wildcard allows or remembered session grants.
            denied = next(
                (
                    rule
                    for rule in [*self.rules, *self._session_rules]
                    if rule.action == "deny" and _match_rule(rule, category, target)
                ),
                None,
            )
            blocked = self.mode == "plan" or denied is not None
            scope = "Antigravity tool" if category == "antigravity" else "Desktop access"
            return PermissionDecision(
                category=category,
                target=target,
                action="deny" if blocked else "ask",
                matching_rule=denied,
                reason=(
                    f"{scope} blocked by mode or policy" if blocked
                    else "Antigravity requests one-time approval" if category == "antigravity"
                    else "This action affects the host desktop and requires one-time approval"
                ),
                remember_pattern="",
                elevated_floor=True,
            )
        if self.yolo:
            return PermissionDecision(
                category=category,
                target=target.strip() or "*",
                action="allow",
                matching_rule=None,
                reason="YOLO mode: all operations allowed",
                remember_pattern="*",
            )
        normalized = target.strip() or "*"
        # Hard denies for secrets on read/edit.
        if category in {PermissionCategory.READ, PermissionCategory.EDIT} and is_secret_path(
            normalized
        ):
            return PermissionDecision(
                category=category,
                target=normalized,
                action="deny",
                matching_rule=None,
                reason="secret or credential path denied",
                remember_pattern=normalized,
            )

        if category == PermissionCategory.BASH:
            hard = self._hard_bash_deny(normalized)
            if hard is not None:
                return hard

        if self.mode == "plan":
            plan = self._plan_mode_gate(category, normalized)
            if plan is not None:
                return plan

        matching: PermissionRule | None = None
        for rule in [*self.rules, *self._session_rules]:
            if _match_rule(rule, category, normalized):
                matching = rule

        if matching is None:
            action: PermissionAction = "ask"
            reason = "no matching rule; default ask"
        else:
            action = matching.action
            reason = matching.reason or f"matched {matching.pattern}"

        # The built-in balanced policy asks for arbitrary shell execution, but
        # does not interrupt users for commands the parser can prove are
        # read-only and confined to the workspace. A remembered session rule
        # remains authoritative, including an explicit ask. Read-only git
        # commands that still dump unscoped patch output are excluded: they
        # can expose committed secrets without naming a path.
        if (
            category == PermissionCategory.BASH
            and action == "ask"
            and matching is not None
            and matching.reason == "non-read-only shell commands require approval"
            and not any(rule is matching for rule in self._session_rules)
            and self.is_readonly_command(normalized)
            and not _command_has_external_path(normalized)
            and not _git_unscoped_patch_output(normalized)
            and not _unscoped_hidden_search(normalized)
        ):
            action = "allow"
            reason = "read-only workspace shell command allowed"

        if action == "ask" and self.auto_approve and not (
            category == PermissionCategory.BASH and _unscoped_hidden_search(normalized)
        ):
            # --auto never overrides explicit deny; only ask → allow.
            action = "allow"
            reason = f"{reason} (auto-approved)"

        elevated: PermissionDecision | None = None
        if category == PermissionCategory.BASH and action == "allow":
            # Apply the elevated-risk floor *after* ordinary auto-approval and
            # static wildcard allows. Only an exact non-wildcard rule bypasses it.
            elevated = self._elevated_bash_ask(normalized)
            if elevated is not None:
                action = elevated.action
                reason = elevated.reason
                matching = elevated.matching_rule

        return PermissionDecision(
            category=category,
            target=normalized,
            action=action,
            matching_rule=matching,
            reason=reason,
            remember_pattern=self._remember_pattern(category, normalized),
            elevated_floor=elevated is not None,
        )

    def _remember_pattern(self, category: str, target: str) -> str:
        _ = category
        return target

    def _hard_bash_deny(self, command: str) -> PermissionDecision | None:
        try:
            tokens = shlex.split(command)
        except ValueError:
            tokens = []
        normalized_tokens = " ".join(tokens)

        segments = _split_shell_commands(command) or [command]
        segment_normalized: list[str] = []
        for segment in segments:
            try:
                seg_tokens = shlex.split(segment)
            except ValueError:
                seg_tokens = []
            if seg_tokens:
                segment_normalized.append(" ".join(seg_tokens))
            effective_tokens = _effective_shell_tokens(seg_tokens)
            effective_program = _program_name(effective_tokens[0]) if effective_tokens else ""

            if effective_program in {"env", "printenv"}:
                return PermissionDecision(
                    category=PermissionCategory.BASH,
                    target=command,
                    action="deny",
                    matching_rule=None,
                    reason="credential dump denied",
                    remember_pattern=command,
                )

            if self.auto_approve and _is_env_dump(seg_tokens):
                return PermissionDecision(
                    category=PermissionCategory.BASH,
                    target=command,
                    action="deny",
                    matching_rule=None,
                    reason="environment dump denied under auto-approval",
                    remember_pattern=command,
                )

            if self.auto_approve and _contains_executing_interpreter(seg_tokens):
                return PermissionDecision(
                    category=PermissionCategory.BASH,
                    target=command,
                    action="deny",
                    matching_rule=None,
                    reason="interpreter, eval, and indirect execution commands cannot be auto-approved",
                    remember_pattern=command,
                )

            scan_tokens = [*seg_tokens]
            for extra in effective_tokens:
                if extra not in scan_tokens:
                    scan_tokens.append(extra)
            for index, token in enumerate(scan_tokens):
                if _is_secret_shell_token(token):
                    return PermissionDecision(
                        category=PermissionCategory.BASH,
                        target=command,
                        action="deny",
                        matching_rule=None,
                        reason="secret or credential path denied",
                        remember_pattern=command,
                    )
                program = Path(token).name.lower()
                if program != "git":
                    continue
                remaining = scan_tokens[index + 1 :]
                if any(part in {"push", "clean", "filter-branch"} for part in remaining) or (
                    "reset" in remaining and "--hard" in remaining
                ):
                    return PermissionDecision(
                        category=PermissionCategory.BASH,
                        target=command,
                        action="deny",
                        matching_rule=None,
                        reason="destructive git command denied",
                        remember_pattern=command,
                    )
                if self.auto_approve and not self.is_readonly_command(command):
                    return PermissionDecision(
                        category=PermissionCategory.BASH,
                        target=command,
                        action="deny",
                        matching_rule=None,
                        reason="mutating or unrecognized git commands are not auto-approved",
                        remember_pattern=command,
                    )

        if self.auto_approve and _has_ambiguous_shell_expansion(command):
            return PermissionDecision(
                category=PermissionCategory.BASH,
                target=command,
                action="deny",
                matching_rule=None,
                reason="ambiguous shell expansion cannot be auto-approved",
                remember_pattern=command,
            )

        for pat in _ALWAYS_DENY_BASH:
            # Scan both the source and shlex-normalized tokens. Shell quote
            # fragments such as ``r''m`` execute as ``rm`` but deliberately do
            # not contain the raw substring matched by the policy regex.
            if (
                pat.search(command)
                or (normalized_tokens and pat.search(normalized_tokens))
                or any(pat.search(seg_norm) for seg_norm in segment_normalized)
            ):
                return PermissionDecision(
                    category=PermissionCategory.BASH,
                    target=command,
                    action="deny",
                    matching_rule=None,
                    reason="destructive or secret-exposing command denied",
                    remember_pattern=command,
                )
        lowered = command.lower()
        if "aws_secret" in lowered or "private key" in lowered:
            return PermissionDecision(
                category=PermissionCategory.BASH,
                target=command,
                action="deny",
                matching_rule=None,
                reason="credential dump denied",
                remember_pattern=command,
            )
        return None

    def _elevated_bash_ask(self, command: str) -> PermissionDecision | None:
        """Force ask for risky commands unless an exact non-wildcard allow rule matched."""
        exact_allowed = any(
            r.action == "allow"
            and not any(meta in r.pattern for meta in _GLOB_META)
            and _match_rule(r, PermissionCategory.BASH, command)
            for r in (*self.rules, *self._session_rules)
        )
        if exact_allowed:
            return None
        try:
            tokens = shlex.split(command)
        except ValueError:
            tokens = []
        normalized_tokens = " ".join(tokens)
        segment_norms: list[str] = []
        unsafe_filter = False
        for seg in _split_shell_commands(command) or [command]:
            try:
                seg_toks = shlex.split(seg)
            except ValueError:
                seg_toks = []
            if seg_toks:
                segment_norms.append(" ".join(seg_toks))
            eff = _effective_shell_tokens(seg_toks)
            if (
                eff
                and _program_name(eff[0]) in _READ_ONLY_FILTER_FLAGS
                and not self.is_readonly_command(command)
            ):
                unsafe_filter = True
        if unsafe_filter or any(
            pat.search(command)
            or (normalized_tokens and pat.search(normalized_tokens))
            or any(pat.search(seg_norm) for seg_norm in segment_norms)
            for pat in _ALWAYS_ASK_BASH
        ):
            return PermissionDecision(
                category=PermissionCategory.BASH,
                target=command,
                action="ask",
                matching_rule=None,
                reason="elevated-risk shell command requires approval",
                remember_pattern=self._remember_pattern(PermissionCategory.BASH, command),
                elevated_floor=True,
            )
        return None

    def _plan_mode_gate(self, category: str, target: str) -> PermissionDecision | None:
        if category == PermissionCategory.EDIT:
            return PermissionDecision(
                category=category,
                target=target,
                action="deny",
                matching_rule=None,
                reason="plan mode forbids file edits",
                remember_pattern=target,
            )
        if category == PermissionCategory.GITHUB:
            operation = target.split(":", 1)[0].strip().lower()
            if operation in {"create", "push", "checkout", "comment"}:
                return PermissionDecision(
                    category=category,
                    target=target,
                    action="deny",
                    matching_rule=None,
                    reason="plan mode forbids GitHub mutations",
                    remember_pattern=target,
                )
        if category == PermissionCategory.BASH:
            if not self.is_readonly_command(target):
                return PermissionDecision(
                    category=category,
                    target=target,
                    action="deny",
                    matching_rule=None,
                    reason="plan mode forbids mutating shell commands",
                    remember_pattern=target,
                )
            if _command_has_external_path(target):
                return PermissionDecision(
                    category=category,
                    target=target,
                    action="deny",
                    matching_rule=None,
                    reason="plan mode forbids filesystem access outside the workspace",
                    remember_pattern=target,
                )
        return None

    @staticmethod
    def is_readonly_command(command: str) -> bool:
        cmd = command.strip()
        if not cmd:
            return True
        if _has_ambiguous_shell_expansion(cmd):
            return False
        segments = _split_pipeline(cmd)
        if len(segments) > 1:
            # A pipeline is read-only only if EVERY segment is individually a
            # read-only command. This rejects exfiltration forms such as
            # ``cat secret | nc host`` (cat is not a whitelisted read-only
            # program and nc is absent).
            return all(PermissionEngine.is_readonly_command(seg) for seg in segments)
        if _is_redirecting(cmd) or _is_compound(cmd):
            # Redirection can clobber/leak; control-flow chains (&&, ||, ;, &)
            # can hide a mutating or exfiltrating second command. Neither is
            # auto-approvable.
            return False
        lowered = cmd.lower()
        if _MUTATING_GIT.search(lowered):
            return False
        try:
            tokens = shlex.split(cmd)
        except ValueError:
            return False
        if not tokens:
            return True
        # Only the literal, unqualified executable names below are trusted.
        # Reducing ``./git`` or ``bin/rg`` to a basename would let a repository
        # replace a supposedly read-only utility with arbitrary executable code.
        source_program = cmd.split(None, 1)[0]
        program = tokens[0]
        if source_program != program:
            return False
        if program == "git":
            return _is_readonly_git(tokens[1:])
        if program == "rg":
            return _is_readonly_rg(tokens[1:])
        if program == "pwd":
            return len(tokens) == 1
        if program == "find":
            return not any(_is_mutating_find_flag(token) for token in tokens[1:])
        if program == "sed" or program in _READ_ONLY_FILTER_FLAGS:
            return _is_readonly_filter(program, tokens[1:])
        return program in _READ_ONLY_PROGRAMS

    @staticmethod
    def is_safe_verification_chain(command: str) -> bool:
        """Return True for narrow ``&&`` verification chains safe in ``auto`` mode.

        Wired only into ``is_uncertain_shell()`` — never ``is_readonly_command()``
        — so ``plan`` mode still denies every test/check chain and interactive
        ``normal`` mode still asks.
        """
        if _has_ambiguous_shell_expansion(command) or _is_redirecting(command):
            return False
        segments = _split_safe_and_chain(command)
        if segments is None:
            return False
        saw_verification = False
        for segment in segments:
            try:
                seg_tokens = shlex.split(segment)
            except ValueError:
                return False
            if not seg_tokens:
                return False
            if _is_safe_workspace_cd(segment, seg_tokens):
                continue
            if _is_safe_verification_segment(seg_tokens):
                saw_verification = True
                continue
            return False
        return saw_verification

    @staticmethod
    def is_uncertain_shell(command: str) -> bool:
        if _has_ambiguous_shell_expansion(command) or _is_redirecting(command):
            return True
        segments = _split_pipeline(command)
        if len(segments) > 1:
            # A read-only pipeline is not uncertain; anything else is.
            return not all(PermissionEngine.is_readonly_command(seg) for seg in segments)
        if _is_compound(command):
            return not PermissionEngine.is_safe_verification_chain(command)
        try:
            tokens = shlex.split(command)
        except ValueError:
            return True
        if not tokens:
            return False
        program = Path(tokens[0]).name.lower()
        return program in {"sh", "bash", "zsh", "ksh", "dash"} and any(
            token in {"-c", "-lc"} for token in tokens[1:]
        )


def _is_readonly_filter(program: str, args: list[str]) -> bool:
    if program == "sed":
        if len(args) < 2 or args[0] != "-n" or not _SED_PRINT.fullmatch(args[1]):
            return False
        args = args[2:]
    operands = 0
    options = True
    for arg in args:
        if options and arg == "--":
            options = False
        elif options and arg.startswith("-") and arg != "-":
            flags = _READ_ONLY_FILTER_FLAGS.get(program)
            if flags is None or not flags.fullmatch(arg):
                return False
        else:
            operands += 1
    # uniq's second positional argument is an output filename.
    return program != "uniq" or operands <= 1


def _is_compound(command: str) -> bool:
    """Detect pipes, chains, redirects, substitutions, subshells, groups, heredocs."""
    # Rough conservative scan - not a full shell parser. /dev/null stream
    # discards (2>/dev/null) are harmless and excluded.
    command = _DEVNULL_REDIRECT.sub("", command)
    if _has_ambiguous_shell_expansion(command):
        return True
    specials = ("|", "&&", "||", ";", "&", "`", "$(", "${", ">", "<", ">>", "\n", "(", ")")
    in_single = False
    in_double = False
    i = 0
    n = len(command)
    while i < n:
        ch = command[i]
        if ch == "\\" and not in_single:
            i += 2
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            for sp in specials:
                if command.startswith(sp, i):
                    return True
            if (
                ch == "{"
                and (i == 0 or command[i - 1].isspace() or command[i - 1] in "|&;(\n")
                and (i + 1 < n and command[i + 1].isspace())
            ):
                return True
            if (
                ch == "}"
                and (i == 0 or command[i - 1].isspace() or command[i - 1] in ";\n")
                and (i + 1 >= n or command[i + 1].isspace() or command[i + 1] in "|&;)\n")
            ):
                return True
        i += 1
    try:
        shlex.split(command)
    except ValueError:
        return True
    return False


def _split_pipeline(command: str) -> list[str]:
    """Split a command on unquoted ``|`` into its constituent segments.

    Only simple ``cmd | cmd | cmd`` pipes are handled; control-flow operators
    (``&&``, ``||``, ``;``) inside a segment are rejected upstream by the
    ambiguity/redirect checks before this is consulted.
    """
    segments: list[str] = []
    current: list[str] = []
    in_single = False
    in_double = False
    i = 0
    while i < len(command):
        ch = command[i]
        if ch == "'" and not in_double:
            in_single = not in_single
            current.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            current.append(ch)
        elif ch == "|" and not in_single and not in_double:
            segments.append("".join(current))
            current = []
        else:
            current.append(ch)
        i += 1
    segments.append("".join(current))
    return segments


def _is_redirecting(command: str) -> bool:
    """Return true when the command redraws to/from a real file (not /dev/null).

    Discarding a stream to ``/dev/null`` (``2>/dev/null``, ``>/dev/null``,
    ``&>/dev/null``) is harmless — it only sinks bytes, never clobbers a file or
    reads a secret into a program — so it does NOT make a command mutating. Any
    redirection to an actual file (``> out.txt``, ``>> log``) or reading a real
    file via ``<`` (besides ``/dev/null``) is never auto-approved: it can
    overwrite files or exfiltrate content. Output capture is the responsibility
    of the shell-tool wrapper, not the model's own redirection.
    """
    stripped = _DEVNULL_REDIRECT.sub("", command)
    in_single = False
    in_double = False
    i = 0
    while i < len(stripped):
        ch = stripped[i]
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch == ">":
                return True
            if ch == "<":
                return True
        i += 1
    return False


def _has_ambiguous_shell_expansion(command: str) -> bool:
    """Return true when the shell can derive arguments hidden from ``shlex``.

    Expansion is safe to approve only after it has happened, but executing a
    command to discover its expansion introduces a TOCTOU boundary. Auto mode
    therefore fails closed on variable/command/ANSI-C expansion and on brace
    forms that the shell expands into multiple arguments. Single-quoted and
    backslash-escaped literals remain ordinary arguments.
    """

    in_single = False
    in_double = False
    index = 0
    while index < len(command):
        char = command[index]
        if char == "\\" and not in_single:
            index += 2
            continue
        if char == "'" and not in_double:
            in_single = not in_single
            index += 1
            continue
        if char == '"' and not in_single:
            in_double = not in_double
            index += 1
            continue
        if not in_single and char in {"$", "`"}:
            return True
        if not in_single and not in_double and char == "{":
            closing = command.find("}", index + 1)
            if closing >= 0:
                body = command[index + 1 : closing]
                if "," in body or ".." in body:
                    return True
        index += 1
    return False


def _is_mutating_find_flag(token: str) -> bool:
    name = token.split("=", 1)[0]
    return name in _FIND_MUTATING_FLAGS or name.startswith(("-exec", "-ok", "-fprint", "-fprintf"))


# Short flag cluster carrying a joined value, e.g. ``-f/etc/passwd`` or
# ``-F~/log``: the characters after the flag letter are a path candidate.
_SHORT_FLAG_JOINED_VALUE = re.compile(r"^-[a-zA-Z].{1,}")
# Windows drive prefix (``C:`` alone or ``C:\...``/``C:/...``) — its colon
# does not introduce a git ``<rev>:<path>`` object path.
_WINDOWS_DRIVE_PATH = re.compile(r"^[A-Za-z]:(?:$|[\\/])")


def _git_object_path_candidate(value: str) -> str | None:
    """Return the path part of a git ``<rev>:<path>`` object token, if any.

    URLs (``scheme://``) and Windows drive paths are excluded so ordinary
    arguments are not misread as object syntax.
    """
    if ":" not in value or "://" in value or _WINDOWS_DRIVE_PATH.match(value):
        return None
    return value.rsplit(":", 1)[1]


def _is_secret_shell_token(token: str) -> bool:
    """Detect direct or secret-specific glob path arguments.

    The permission engine cannot expand model-provided globs safely without a
    workspace/cwd and a new TOCTOU window. Instead, recognize patterns that are
    specific enough to target Noah's denied filename families while leaving
    broad, ordinary source globs such as ``src/*.py`` untouched. Flag-joined
    values (``-f.env``) and git ``<rev>:<path>`` object syntax (``HEAD:.env``)
    are scanned as path candidates as well.
    """

    base_tokens = [token]
    stripped_group = token.strip("(){};")
    if stripped_group and stripped_group != token:
        base_tokens.append(stripped_group)
    values: list[str] = []
    for item in base_tokens:
        if item.startswith("-") and "=" in item:
            values.extend(item.split("=", 1)[1:])
        elif _SHORT_FLAG_JOINED_VALUE.match(item):
            values.append(item[2:])
        else:
            values.append(item)
    candidates = list(values)
    for value in values:
        git_object_path = _git_object_path_candidate(value)
        if git_object_path is not None:
            candidates.append(git_object_path)
    for candidate in candidates:
        if is_secret_path(candidate):
            return True
        for component in Path(candidate).parts:
            if _glob_component_may_match_secret(component):
                return True
    return False


def _glob_component_may_match_secret(component: str) -> bool:
    pattern = component.lower()
    if not any(marker in pattern for marker in _GLOB_META):
        return False
    literal_runs = _glob_literal_runs(pattern)
    specificity = _glob_pattern_specificity(pattern)

    # Every .env.* name except the three exact templates is denied. A wildcard
    # in this namespace can therefore never be proven to select only an allow.
    if pattern.startswith(".env."):
        return True

    if specificity >= 2 and any(
        fnmatch.fnmatchcase(probe, pattern) for probe in _DOT_SECRET_GLOB_PROBES
    ):
        return True

    for probe in _BASENAME_SECRET_GLOB_PROBES:
        if not fnmatch.fnmatchcase(probe, pattern):
            continue
        stem = probe.rsplit(".", 1)[0]
        distinctive = [fragment for run in literal_runs for fragment in run.split(".")]
        if any(len(fragment) >= 2 and fragment in stem for fragment in distinctive):
            return True

    return specificity >= 2 and any(
        fnmatch.fnmatchcase(probe, pattern) for probe in _SUFFIX_SECRET_GLOB_PROBES
    )


def _glob_literal_runs(pattern: str) -> list[str]:
    """Return literal runs, retaining classes that name one distinct character."""

    runs: list[str] = []
    current: list[str] = []
    index = 0
    while index < len(pattern):
        char = pattern[index]
        if char in {"*", "?"}:
            if current:
                runs.append("".join(current))
                current = []
            index += 1
            continue
        if char == "[":
            closing = pattern.find("]", index + 1)
            if closing < 0:
                current.append(char)
                index += 1
                continue
            members = pattern[index + 1 : closing]
            if members and not members.startswith(("!", "^")) and len(set(members)) == 1:
                current.append(members[0])
            elif current:
                runs.append("".join(current))
                current = []
            index = closing + 1
            continue
        current.append(char)
        index += 1
    if current:
        runs.append("".join(current))
    return runs


def _glob_pattern_specificity(pattern: str) -> int:
    """Count literal and character-class constraints in a shell glob."""

    specificity = 0
    index = 0
    while index < len(pattern):
        char = pattern[index]
        if char in {"*", "?"}:
            index += 1
            continue
        if char == "[":
            closing = pattern.find("]", index + 1)
            if closing >= 0:
                specificity += 1
                index = closing + 1
                continue
        specificity += 1
        index += 1
    return specificity


def _split_shell_commands(command: str) -> list[str]:
    """Split a shell command on unquoted command/pipeline/subshell/group separators."""

    segments: list[str] = []
    current: list[str] = []
    in_single = False
    in_double = False
    subst_paren_depth = 0
    i = 0
    n = len(command)
    while i < n:
        ch = command[i]
        if ch == "\\" and not in_single:
            current.append(command[i : i + 2])
            i += 2
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            current.append(ch)
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            current.append(ch)
            i += 1
            continue
        if not in_single and not in_double:
            if command.startswith("$(", i):
                subst_paren_depth += 1
                current.append("$(")
                i += 2
                continue
            if ch == "(" and subst_paren_depth > 0:
                subst_paren_depth += 1
                current.append(ch)
                i += 1
                continue
            if ch == ")" and subst_paren_depth > 0:
                subst_paren_depth -= 1
                current.append(ch)
                i += 1
                continue
            if command.startswith(("&&", "||"), i):
                seg = "".join(current).strip()
                if seg:
                    segments.append(seg)
                current = []
                i += 2
                continue
            if (
                ch in {"|", ";", "\n", "(", ")"}
                or (
                    ch == "&"
                    and (i + 1 >= n or command[i + 1] not in {">", "<"})
                    and (i == 0 or command[i - 1] not in {">", "<"})
                )
                or (
                    ch == "{"
                    and (i == 0 or command[i - 1].isspace() or command[i - 1] in "|&;(\n")
                    and (i + 1 < n and command[i + 1].isspace())
                )
                or (
                    ch == "}"
                    and not "".join(current).strip()
                    and (i + 1 >= n or command[i + 1].isspace() or command[i + 1] in "|&;)\n")
                )
            ):
                seg = "".join(current).strip()
                if seg:
                    segments.append(seg)
                current = []
                i += 1
                continue
        current.append(ch)
        i += 1
    tail = "".join(current).strip()
    if tail:
        segments.append(tail)
    return segments


def _scopes_specific_path(token: str) -> bool:
    """Return True when a pathspec narrows output below repository-wide ``.``."""

    cleaned = token.strip()
    if not cleaned:
        return False
    normalized = cleaned.rstrip("/")
    if normalized in {"", ".", "./", "..", "*"}:
        return False
    return not (cleaned.startswith("./") and normalized[2:].lstrip("/") in {"", "*", "**"})


def _git_segment_unscoped_patch(tokens: list[str]) -> bool:
    if len(tokens) < 2 or _program_name(tokens[0]) != "git":
        return False
    if tokens[1].lower() not in _GIT_PATCH_SUBCOMMANDS:
        return False
    patch_requested = False
    patch_suppressed = False
    args = tokens[2:]
    for index, token in enumerate(args):
        if token == "--":
            if any(_scopes_specific_path(item) for item in args[index + 1 :]):
                return False
            break
        lowered = token.lower()
        name = lowered.split("=", 1)[0]
        if lowered == "-p" or name == "--patch":
            patch_requested = True
            continue
        if lowered == "-s" or name in _GIT_NON_PATCH_OUTPUT_FLAGS:
            patch_suppressed = True
            continue
        if not token.startswith("-"):
            if ":" in token and "://" not in token:
                target_path = token.rsplit(":", 1)[1]
                if _scopes_specific_path(target_path):
                    return False
            elif "/" in token and _scopes_specific_path(token):
                return False
    return patch_requested or not patch_suppressed


def _git_unscoped_patch_output(command: str) -> bool:
    """Detect read-only git commands (including pipelines) dumping unscoped patches."""

    for segment in _split_shell_commands(command) or [command]:
        try:
            tokens = shlex.split(segment)
        except ValueError:
            continue
        if _git_segment_unscoped_patch(tokens):
            return True
    return False


_SEARCH_HIDDEN_LONG_FLAGS = frozenset(
    {"--hidden", "--no-ignore", "--no-ignore-dot", "--no-ignore-vcs", "--unrestricted"}
)


def _unscoped_hidden_search(command: str) -> bool:
    """Detect ``rg``/``grep``/``find`` searching hidden/ignored files without path scope."""

    for segment in _split_shell_commands(command) or [command]:
        try:
            tokens = _effective_shell_tokens(shlex.split(segment))
        except ValueError:
            continue
        if not tokens:
            continue
        program = _program_name(tokens[0])
        if program not in {"rg", "grep", "egrep", "fgrep", "find"}:
            continue
        hidden_flag = False
        positionals: list[str] = []
        options_done = False
        for token in tokens[1:]:
            if not options_done and token == "--":
                options_done = True
                continue
            if not options_done and token.startswith("-") and token != "-":
                lowered = token.lower().split("=", 1)[0]
                if lowered in _SEARCH_HIDDEN_LONG_FLAGS or (
                    not token.startswith("--") and ("." in token[1:] or "u" in token[1:])
                ):
                    hidden_flag = True
                continue
            positionals.append(token)
        if not hidden_flag:
            continue
        # For rg/grep the first positional is the pattern; remaining positionals are paths.
        path_args = positionals if program == "find" else positionals[1:]
        if not any(_scopes_specific_path(p) for p in path_args):
            return True
    return False


def _is_readonly_git(args: list[str]) -> bool:
    if not args:
        return False
    subcommand = args[0].lower()
    if subcommand not in _READ_ONLY_GIT_SUBCOMMANDS:
        return False
    subcommand_args = args[1:]
    if subcommand == "branch":
        return _is_readonly_git_branch(subcommand_args)
    options_done = False
    for token in subcommand_args:
        if token == "--":
            options_done = True
            continue
        if options_done:
            continue
        name = token.lower().split("=", 1)[0]
        if name in _GIT_READ_UNSAFE_FLAGS or (
            name.startswith("--")
            and any(unsafe.startswith(name) for unsafe in _GIT_READ_UNSAFE_FLAGS)
        ):
            return False
    return True


def _is_readonly_git_branch(args: list[str]) -> bool:
    """Recognize branch listing/query forms without admitting ref mutations."""

    if not args:
        return True
    listing = False
    options_done = False
    expects_value = False
    for token in args:
        lowered = token.lower()
        if expects_value:
            expects_value = False
            continue
        if options_done:
            if not listing:
                return False
            continue
        if lowered == "--":
            options_done = True
            continue
        if lowered.startswith("--"):
            name = lowered.split("=", 1)[0]
            if name in _GIT_BRANCH_MUTATING_LONG_FLAGS:
                return False
            if name not in _GIT_BRANCH_LIST_LONG_FLAGS:
                return False
            if name in _GIT_BRANCH_LIST_ACTION_LONG_FLAGS:
                listing = True
            if "=" not in lowered and name in _GIT_BRANCH_VALUE_LONG_FLAGS:
                expects_value = True
            continue
        if lowered.startswith("-") and lowered != "-":
            flags = lowered[1:]
            if any(flag in _GIT_BRANCH_MUTATING_SHORT_FLAGS for flag in flags):
                return False
            if not flags or any(flag not in _GIT_BRANCH_LIST_SHORT_FLAGS for flag in flags):
                return False
            if any(flag in _GIT_BRANCH_LIST_ACTION_SHORT_FLAGS for flag in flags):
                listing = True
            continue
        # A bare branch name creates a ref unless a listing/query option has
        # selected the non-mutating synopsis.
        if not listing:
            return False
    return not expects_value


def _is_readonly_rg(args: list[str]) -> bool:
    options_done = False
    for token in args:
        if token == "--":
            options_done = True
            continue
        if options_done:
            continue
        lowered = token.lower()
        name = lowered.split("=", 1)[0]
        if name in _RG_UNSAFE_LONG_FLAGS:
            return False
        if lowered.startswith("-") and not lowered.startswith("--") and "z" in lowered[1:]:
            # -z/--search-zip launches external decompressors.
            return False
    return True


def _command_has_external_path(command: str) -> bool:
    try:
        tokens = shlex.split(command)
    except ValueError:
        return True
    for token in tokens:
        if token.startswith("-") and "=" in token:
            pieces = token.split("=", 1)[1:]
        elif _SHORT_FLAG_JOINED_VALUE.match(token):
            # Short flag cluster with a joined value: -f/etc/passwd, -F~/log.
            pieces = [token[2:]]
        elif token.startswith("-"):
            continue
        else:
            pieces = [token]
        for piece in pieces:
            # Fail closed on expansion syntax: $HOME, ${HOME}, and `cmd`
            # resolve outside the workspace at execution time, so a plan-mode
            # readonly allow must never treat them as internal paths.
            if "$" in piece or "`" in piece:
                return True
            if piece.startswith(("~", "/")) or piece == "..":
                return True
            if ".." in Path(piece).parts:
                return True
    return False


_ENV_DUMP_PROGRAMS = frozenset({"set", "declare", "local", "typeset", "readonly", "export"})
_AUTO_ENV_INTERPRETERS = frozenset(
    {
        "python",
        "python3",
        "node",
        "nodejs",
        "bun",
        "deno",
        "tsx",
        "ts-node",
        "perl",
        "ruby",
        "php",
        "lua",
        "luajit",
    }
)
_PYTHON_INTERPRETER_NAME = re.compile(r"(?:pythonw?|pypy)(?:\d+(?:\.\d+)*)?t?")
_AUTO_INTERPRETER_NAME = re.compile(
    r"(?:pythonw?|pypy)(?:\d+(?:\.\d+)*)?t?|node(?:js)?|bun|deno|tsx|ts-node|perl|ruby|php|lua(?:jit|\d+(?:\.\d+)*)?|(?:ba|z|k|da)?sh"
)
_SAFE_PYTHON_UNITTEST_FLAGS = re.compile(r"-[BIqsuEO]+")
_SAFE_PYTHON_CHECK_MODULES = frozenset(
    {
        "unittest",
        "pytest",
        "mypy",
        "ruff",
        "pyright",
        "basedpyright",
        "ty",
        "flake8",
        "py_compile",
        "compileall",
    }
)
_SAFE_UV_RUN_FLAGS = frozenset(
    {
        "--no-sync",
        "--locked",
        "--frozen",
        "--offline",
        "-q",
        "--quiet",
        "--no-project",
        "--isolated",
        "--no-dev",
        "--only-dev",
        "--no-config",
        "--all-extras",
        "--all-groups",
    }
)
_SAFE_NODE_TEST_BOOL_FLAGS = frozenset(
    {
        "--test",
        "--test-only",
        "--test-force-exit",
        "--experimental-strip-types",
        "--no-warnings",
        "--enable-source-maps",
    }
)
_SAFE_NODE_TEST_VALUE_FLAGS = frozenset(
    {
        "--test-name-pattern",
        "--test-skip-pattern",
        "--test-concurrency",
        "--test-timeout",
        "--test-shard",
    }
)
_SAFE_NODE_TEST_REPORTERS = frozenset({"spec", "tap", "dot", "junit", "lcov"})
_SAFE_BUN_SCRIPTS = frozenset(
    {"test", "check", "lint", "typecheck", "build", "format:check", "fmt:check", "verify"}
)
_BUN_UNSAFE_FLAGS = frozenset(
    {"--preload", "-r", "--env-file", "-e", "--eval", "-p", "--print", "-c", "--config", "--cwd"}
)
_DENO_UNSAFE_FLAGS = frozenset({"--env-file", "--preload", "--eval", "-e"})
_DENO_UNSAFE_SCHEMES = ("http://", "https://", "data:", "npm:", "jsr:", "file:")
_SAFE_PYTHON_DIRECT_VERIFIERS = frozenset(
    {"pytest", "mypy", "pyright", "basedpyright", "flake8", "tox", "nox"}
)
_SAFE_JS_DIRECT_VERIFIERS = frozenset(
    {"vitest", "jest", "tsc", "eslint", "oxlint", "mocha", "svelte-check", "vue-tsc"}
)
_SAFE_JS_PACKAGE_SCRIPTS = frozenset(
    {"test", "lint", "typecheck", "check", "build", "format:check", "fmt:check", "verify"}
)
_JS_PACKAGE_UNSAFE_FLAGS = frozenset(
    {"--prefix", "--cwd", "--dir", "-C", "--userconfig", "--globalconfig", "--script-shell"}
)
_GO_UNSAFE_FLAGS = frozenset({"-exec", "--exec", "-toolexec", "--toolexec"})
_RAKE_UNSAFE_FLAGS = frozenset(
    {
        "-f",
        "--rakefile",
        "-e",
        "--execute",
        "-E",
        "--execute-continue",
        "-r",
        "--require",
        "-I",
        "--libdir",
        "-R",
        "--rakelibdir",
        "-C",
        "--directory",
        "-g",
        "--system",
    }
)
_SAFE_MVN_GOALS = frozenset({"test", "verify", "compile", "test-compile", "check"})
_MVN_UNSAFE_FLAGS = frozenset(
    {"-f", "--file", "-s", "--settings", "-gs", "--global-settings", "-t", "--toolchains"}
)
_MVN_VALUE_FLAGS = frozenset(
    {"-pl", "--projects", "-P", "--activate-profiles", "-T", "--threads", "-rf", "--resume-from"}
)
_SAFE_GRADLE_TASKS = frozenset({"test", "check", "build"})
_GRADLE_UNSAFE_FLAGS = frozenset(
    {
        "-I",
        "--init-script",
        "-b",
        "--build-file",
        "-c",
        "--settings-file",
        "-p",
        "--project-dir",
        "-g",
        "--gradle-user-home",
    }
)
_SAFE_COMPOSER_SCRIPTS = frozenset({"test", "lint", "analyse", "check", "validate"})
_SAFE_MAKE_TARGETS = frozenset({"test", "check", "lint", "build"})
_SAFE_MAKE_FLAGS = frozenset(
    {
        "-s",
        "--silent",
        "--quiet",
        "-k",
        "--keep-going",
        "-n",
        "--just-print",
        "--dry-run",
        "-B",
        "--always-make",
    }
)
_SAFE_MAKE_JOBS_RE = re.compile(r"-j\d+")
_INERT_INTERPRETER_FLAGS = frozenset({"-v", "-V", "-VV", "--version"})
_SHELL_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\+?=.*", re.DOTALL)
_ENV_OPTIONS_WITH_VALUE = frozenset({"-u", "--unset", "-C", "--chdir"})
_ENV_SPLIT_OPTIONS = frozenset({"-S", "--split-string"})
_AUTO_INDIRECT_EXECUTORS = frozenset(
    {"exec", "nohup", "nice", "timeout", "gtimeout", "time", "xargs"}
)


def _program_name(token: str) -> str:
    return Path(token).name.lower().removesuffix(".exe")


def _strip_closing_paren(items: list[str], start: int) -> None:
    if not items or len(items) <= start:
        return
    if items[-1] == ")" and len(items) - 1 > start:
        items.pop()
    elif items[-1].endswith(")") and items[-1].count(")") > items[-1].count("("):
        items[-1] = items[-1][:-1]
        if not items[-1] and len(items) - 1 > start:
            items.pop()


def _effective_shell_tokens(tokens: list[str]) -> list[str]:
    """Resolve the command position through simple shell builtins/wrappers/groups."""

    items = list(tokens)
    index = 0
    while index < len(items):
        while index < len(items) and _SHELL_ASSIGNMENT.fullmatch(items[index]):
            index += 1
        if index >= len(items):
            break
        tok = items[index]
        if tok == "(":
            _strip_closing_paren(items, index)
            index += 1
            continue
        if tok.startswith("(") and tok != "(":
            items[index] = tok[1:]
            _strip_closing_paren(items, index)
            continue
        if tok == "{":
            if len(items) - 1 > index and items[-1] == "}":
                items.pop()
            if len(items) - 1 > index and items[-1].endswith(";"):
                items[-1] = items[-1][:-1]
                if not items[-1]:
                    items.pop()
            index += 1
            continue
        if tok in {")", "}"}:
            index += 1
            continue

        wrapper_start = index
        program = _program_name(items[index])
        if program == "command":
            index += 1
            while index < len(items) and items[index].startswith("-"):
                option = items[index]
                if option in {"-v", "-V"}:
                    # Query-only forms inspect a name without invoking it.
                    return items[wrapper_start:]
                index += 1
                if option == "--":
                    break
            continue
        if program == "builtin":
            index += 1
            if index < len(items) and items[index] == "--":
                index += 1
                continue
            if index < len(items) and items[index].startswith("-"):
                # ``builtin -p/-a/-s`` query builtin metadata; it does not run
                # the following name as a command.
                return items[wrapper_start:]
            continue
        if program == "env":
            index += 1
            while index < len(items):
                token = items[index]
                if _SHELL_ASSIGNMENT.fullmatch(token):
                    index += 1
                    continue
                option_name = token.split("=", 1)[0]
                if option_name in _ENV_SPLIT_OPTIONS:
                    if "=" in token:
                        split_value = token.split("=", 1)[1]
                        remainder = items[index + 1 :]
                    elif index + 1 < len(items):
                        split_value = items[index + 1]
                        remainder = items[index + 2 :]
                    else:
                        return items[wrapper_start:]
                    try:
                        split_tokens = shlex.split(split_value)
                    except ValueError:
                        return items[wrapper_start:]
                    return _effective_shell_tokens([*split_tokens, *remainder])
                if option_name in _ENV_OPTIONS_WITH_VALUE and "=" not in token:
                    index += 2
                    continue
                if token == "--":
                    index += 1
                    break
                if token.startswith("-"):
                    index += 1
                    continue
                break
            if index >= len(items):
                # ``env`` with only options/assignments prints the environment.
                return items[wrapper_start:]
            continue
        break
    result = items[index:]
    while result and result[-1] in {"}", ")"}:
        result.pop()
    if result and result[-1].endswith(";"):
        trimmed = result[-1][:-1]
        result = [*result[:-1], *([trimmed] if trimmed else [])]
    return result


def _is_safe_python_check(program_name: str, remaining: list[str]) -> bool:
    if _PYTHON_INTERPRETER_NAME.fullmatch(program_name) is None:
        return False
    idx = 0
    while idx < len(remaining) and _SAFE_PYTHON_UNITTEST_FLAGS.fullmatch(remaining[idx]):
        idx += 1
    return (
        len(remaining) >= idx + 2
        and remaining[idx] == "-m"
        and remaining[idx + 1] in _SAFE_PYTHON_CHECK_MODULES
    )


def _is_safe_node_check(program_name: str, remaining: list[str]) -> bool:
    if program_name not in {"node", "nodejs"} or not remaining:
        return False
    if remaining[0] in {"--check", "-c"}:
        rest = remaining[1:]
        if rest and rest[0] == "--":
            files = rest[1:]
            return bool(files) and all(bool(item) for item in files)
        return bool(rest) and all(bool(item) and not item.startswith("-") for item in rest)

    saw_test = False
    saw_positional = False
    idx = 0
    while idx < len(remaining):
        tok = remaining[idx]
        if tok == "--":
            break
        if tok.startswith("-"):
            if tok == "--test":
                if saw_positional:
                    return False
                saw_test = True
                idx += 1
                continue
            if tok in _SAFE_NODE_TEST_BOOL_FLAGS:
                idx += 1
                continue
            if "=" in tok:
                flag, value = tok.split("=", 1)
                if flag == "--test-reporter":
                    if value not in _SAFE_NODE_TEST_REPORTERS:
                        return False
                    idx += 1
                    continue
                if flag in _SAFE_NODE_TEST_VALUE_FLAGS and value:
                    idx += 1
                    continue
                return False
            if tok == "--test-reporter":
                if idx + 1 >= len(remaining) or remaining[idx + 1] not in _SAFE_NODE_TEST_REPORTERS:
                    return False
                idx += 2
                continue
            if tok in _SAFE_NODE_TEST_VALUE_FLAGS:
                if idx + 1 >= len(remaining) or remaining[idx + 1].startswith("-"):
                    return False
                idx += 2
                continue
            return False
        saw_positional = True
        idx += 1
    return saw_test


def _is_safe_bun_check(program_name: str, remaining: list[str]) -> bool:
    if program_name != "bun" or not remaining:
        return False
    for tok in remaining:
        flag = tok.split("=", 1)[0]
        if flag in _BUN_UNSAFE_FLAGS or (
            tok.startswith(("-r", "-e", "-p", "-c")) and not tok.startswith("--")
        ):
            return False
    head = remaining[0]
    if head == "run":
        idx = 1
        while idx < len(remaining) and remaining[idx] in {"--silent", "--bun"}:
            idx += 1
        if idx >= len(remaining):
            return False
        script = remaining[idx]
        return "/" not in script and "." not in script and script in _SAFE_BUN_SCRIPTS
    return "/" not in head and "." not in head and head in _SAFE_BUN_SCRIPTS


def _is_safe_deno_check(program_name: str, remaining: list[str]) -> bool:
    if program_name != "deno" or not remaining:
        return False
    sub = remaining[0]
    if sub not in {"test", "check", "lint", "fmt"}:
        return False
    saw_fmt_check = False
    before_dd = True
    for tok in remaining[1:]:
        if tok == "--":
            before_dd = False
            continue
        flag = tok.split("=", 1)[0]
        if flag in _DENO_UNSAFE_FLAGS or (tok.startswith("-e") and not tok.startswith("--")):
            return False
        candidates = [tok]
        if "=" in tok:
            candidates.append(tok.split("=", 1)[1])
        if any(c.lower().startswith(_DENO_UNSAFE_SCHEMES) for c in candidates):
            return False
        if before_dd and tok == "--check":
            saw_fmt_check = True
    return sub != "fmt" or saw_fmt_check


def _is_safe_ruby_check(program_name: str, remaining: list[str]) -> bool:
    if program_name != "ruby" or len(remaining) < 2:
        return False
    saw_check = False
    idx = 0
    while idx < len(remaining) and remaining[idx] in {"-c", "-cw", "-wc", "-w"}:
        if "c" in remaining[idx]:
            saw_check = True
        idx += 1
    if not saw_check or idx >= len(remaining):
        return False
    if remaining[idx] == "--":
        files = remaining[idx + 1 :]
        return bool(files) and all(bool(item) for item in files)
    files = remaining[idx:]
    return bool(files) and all(bool(item) and not item.startswith("-") for item in files)


def _is_safe_php_check(program_name: str, remaining: list[str]) -> bool:
    if program_name != "php" or len(remaining) < 2:
        return False
    saw_lint = False
    idx = 0
    while idx < len(remaining) and remaining[idx] in {"-n", "-l", "--syntax-check"}:
        if remaining[idx] in {"-l", "--syntax-check"}:
            saw_lint = True
        idx += 1
    if not saw_lint or idx >= len(remaining):
        return False
    if remaining[idx] == "--":
        files = remaining[idx + 1 :]
        return len(files) == 1 and bool(files[0])
    files = remaining[idx:]
    return len(files) == 1 and bool(files[0]) and not files[0].startswith("-")


def _is_safe_shell_syntax_check(program_name: str, remaining: list[str]) -> bool:
    if program_name not in {"sh", "bash", "zsh", "dash"} or len(remaining) < 2:
        return False
    if remaining[0] != "-n":
        return False
    files = remaining[1:]
    if files[0] == "--":
        files = files[1:]
        return bool(files) and all(bool(item) for item in files)
    return all(bool(item) and not item.startswith(("-", "+")) for item in files)


def _split_safe_and_chain(command: str) -> list[str] | None:
    """Split ONLY on unquoted ``&&`` (2..8 segments); reject all other shell syntax."""
    if "\n" in command or "\r" in command:
        return None
    segments: list[str] = []
    current: list[str] = []
    in_single = False
    in_double = False
    i = 0
    n = len(command)
    while i < n:
        ch = command[i]
        if ch == "\\" and not in_single:
            if i + 1 >= n:
                return None
            current.append(command[i : i + 2])
            i += 2
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            current.append(ch)
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            current.append(ch)
            i += 1
            continue
        if not in_single and not in_double:
            if command.startswith("&&", i):
                if i + 2 < n and command[i + 2] == "&":
                    return None
                seg = "".join(current).strip()
                if not seg:
                    return None
                segments.append(seg)
                current = []
                i += 2
                continue
            if not ch.isdigit() or i == 0 or command[i - 1].isspace():
                match = _DEVNULL_REDIRECT.match(command, i)
                if match is not None:
                    current.append(" ")
                    i = match.end()
                    continue
            if ch == "#" and (i == 0 or command[i - 1].isspace()):
                return None
            if ch in {"|", ";", "&", "(", ")", "{", "}", "`", "$", "<", ">"}:
                return None
        current.append(ch)
        i += 1
    if in_single or in_double:
        return None
    tail = "".join(current).strip()
    if not tail:
        return None
    segments.append(tail)
    if not (2 <= len(segments) <= 8):
        return None
    return segments


def _is_safe_workspace_cd(raw_segment: str, tokens: list[str]) -> bool:
    """Allow only literal unqualified ``cd [--] <relative-workspace-path>``."""
    stripped = raw_segment.strip()
    if not stripped or not tokens:
        return False
    source_program = stripped.split(None, 1)[0]
    if source_program != "cd" or tokens[0] != "cd":
        return False
    if len(tokens) == 2:
        target = tokens[1]
        if target.startswith("-"):
            return False
    elif len(tokens) == 3 and tokens[1] == "--":
        target = tokens[2]
    else:
        return False
    if not target or target == "-":
        return False
    if target.startswith(("~", "/", "\\")) or _WINDOWS_DRIVE_PATH.match(target):
        return False
    if "$" in target or "`" in target or any(meta in target for meta in _GLOB_META):
        return False
    if ".." in Path(target).parts or ".." in target.replace("\\", "/").split("/"):
        return False
    return not (is_secret_path(target) or _is_secret_shell_token(target))


def _safe_verification_program(exe: str) -> str | None:
    """Return normalized tool name for unqualified binaries or standard local wrappers."""
    if not exe or "\\" in exe or ".." in Path(exe).parts:
        return None
    if "/" not in exe:
        return exe.lower().removesuffix(".exe")
    normalized = exe[2:] if exe.startswith("./") else exe
    if normalized in {"gradlew", "mvnw"}:
        return normalized
    parts = normalized.split("/")
    if len(parts) == 3 and parts[0] in {".venv", "venv"} and parts[1] == "bin" and parts[2]:
        return parts[2].lower().removesuffix(".exe")
    if len(parts) == 3 and parts[0] == "node_modules" and parts[1] == ".bin" and parts[2]:
        return parts[2].lower().removesuffix(".exe")
    if (
        len(parts) == 3
        and parts[0] == "vendor"
        and parts[1] == "bin"
        and parts[2].lower() in {"phpunit", "phpstan", "psalm"}
    ):
        return parts[2].lower()
    return None


def _has_flag_before_dd(args: list[str], flags: frozenset[str]) -> bool:
    for tok in args:
        if tok == "--":
            return False
        if tok in flags:
            return True
    return False


def _is_safe_js_check_tool(program: str, args: list[str]) -> bool:
    if program in _SAFE_JS_DIRECT_VERIFIERS:
        return True
    if program == "biome":
        return (
            bool(args)
            and args[0] in {"check", "lint", "ci", "format"}
            and not any(a.split("=", 1)[0] in {"--write", "--unsafe"} for a in args)
        )
    if program == "prettier":
        return _has_flag_before_dd(
            args, frozenset({"--check", "-c", "--list-different", "-l"})
        ) and not any(a.split("=", 1)[0] in {"--write", "-w"} for a in args)
    if program == "playwright":
        return bool(args) and args[0] == "test"
    if program == "astro":
        return bool(args) and args[0] in {"check", "build"}
    return False


def _is_safe_mvn_args(args: list[str]) -> bool:
    saw_goal = False
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok.startswith("-"):
            flag = tok.split("=", 1)[0]
            if flag in _MVN_UNSAFE_FLAGS or (
                not tok.startswith("--") and tok.startswith(("-f", "-s"))
            ):
                return False
            if flag in _MVN_VALUE_FLAGS and "=" not in tok:
                if idx + 1 >= len(args):
                    return False
                idx += 2
                continue
            idx += 1
            continue
        if tok not in _SAFE_MVN_GOALS:
            return False
        saw_goal = True
        idx += 1
    return saw_goal


def _is_safe_gradle_args(args: list[str]) -> bool:
    saw_task = False
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok.startswith("-"):
            flag = tok.split("=", 1)[0]
            if flag in _GRADLE_UNSAFE_FLAGS or (
                not tok.startswith("--") and tok.startswith(("-I", "-b", "-c", "-p", "-g"))
            ):
                return False
            if flag == "--tests" and "=" not in tok:
                if idx + 1 >= len(args):
                    return False
                idx += 2
                continue
            idx += 1
            continue
        task = tok.rsplit(":", 1)[-1]
        if task not in _SAFE_GRADLE_TASKS and not task.startswith("compile"):
            return False
        saw_task = True
        idx += 1
    return saw_task


def _is_safe_rake_test_args(extra: list[str]) -> bool:
    for tok in extra:
        if tok == "--":
            return False
        if tok.startswith("-"):
            flag = tok.split("=", 1)[0]
            if flag in _RAKE_UNSAFE_FLAGS or (
                not tok.startswith("--")
                and tok.startswith(("-f", "-e", "-E", "-r", "-I", "-R", "-C", "-g"))
            ):
                return False
            continue
        if "=" in tok and tok.split("=", 1)[0] in {"TEST", "TESTOPTS"}:
            continue
        return False
    return True


def _is_safe_make_args(args: list[str]) -> bool:
    saw_target = False
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if "=" in tok:
            return False
        if tok.startswith("-"):
            if tok in _SAFE_MAKE_FLAGS or _SAFE_MAKE_JOBS_RE.fullmatch(tok):
                idx += 1
                continue
            if tok in {"-j", "--jobs"}:
                if idx + 1 < len(args) and args[idx + 1].isdigit():
                    idx += 2
                else:
                    idx += 1
                continue
            return False
        if tok not in _SAFE_MAKE_TARGETS:
            return False
        saw_target = True
        idx += 1
    return saw_target


def _is_safe_verification_segment(tokens: list[str], *, _depth: int = 0) -> bool:
    if _depth > 3 or not tokens:
        return False
    if _contains_executing_interpreter(tokens):
        return False
    idx = 0
    while idx < len(tokens) and _SHELL_ASSIGNMENT.fullmatch(tokens[idx]):
        idx += 1
    if idx >= len(tokens):
        return False
    exe = tokens[idx]
    args = tokens[idx + 1 :]
    program = _safe_verification_program(exe)
    if program is None:
        return False

    # Python runners & wrappers.
    if program in _SAFE_PYTHON_DIRECT_VERIFIERS:
        return True
    if program == "ruff":
        for i, tok in enumerate(args):
            if tok.startswith("-"):
                continue
            return tok == "check" or (
                tok == "format" and _has_flag_before_dd(args[i + 1 :], frozenset({"--check"}))
            )
        return False
    if program == "ty":
        for tok in args:
            if tok.startswith("-"):
                continue
            return tok == "check"
        return False
    if _PYTHON_INTERPRETER_NAME.fullmatch(program) is not None:
        return _is_safe_python_check(program, args)
    if program == "uv":
        run_idx = 0
        while run_idx < len(args) and args[run_idx] in _SAFE_UV_RUN_FLAGS:
            run_idx += 1
        if run_idx >= len(args) or args[run_idx] != "run":
            return False
        inner = args[run_idx + 1 :]
        u = 0
        while u < len(inner) and inner[u] in _SAFE_UV_RUN_FLAGS:
            u += 1
        if u < len(inner) and inner[u] == "--":
            u += 1
        elif u < len(inner) and inner[u].startswith("-"):
            return False
        return _is_safe_verification_segment(inner[u:], _depth=_depth + 1)
    if program in {"poetry", "pdm", "hatch"}:
        r = 0
        while r < len(args) and args[r] in {"-q", "--quiet"}:
            r += 1
        if r >= len(args) or args[r] != "run":
            return False
        inner = args[r + 1 :]
        u = 0
        while u < len(inner) and inner[u] in {"-q", "--quiet"}:
            u += 1
        if u < len(inner) and inner[u] == "--":
            u += 1
        elif u < len(inner) and inner[u].startswith("-"):
            return False
        return _is_safe_verification_segment(inner[u:], _depth=_depth + 1)

    # JS / TS runners & package managers.
    if program in {"npm", "pnpm", "yarn"}:
        for tok in args:
            if tok == "--":
                break
            flag = tok.split("=", 1)[0]
            if flag in _JS_PACKAGE_UNSAFE_FLAGS or (
                tok.startswith("-C") and not tok.startswith("--")
            ):
                return False
        p = 0
        while p < len(args) and args[p] in {"--silent", "-s"}:
            p += 1
        if p >= len(args):
            return False
        if args[p] == "run":
            p += 1
            while p < len(args) and args[p] in {"--silent", "-s", "--if-present"}:
                p += 1
            return p < len(args) and args[p] in _SAFE_JS_PACKAGE_SCRIPTS
        if program == "npm":
            return args[p] == "test"
        return args[p] in _SAFE_JS_PACKAGE_SCRIPTS
    if program == "bun":
        return _is_safe_bun_check(program, args)
    if program == "deno":
        return _is_safe_deno_check(program, args)
    if program in {"node", "nodejs"}:
        return _is_safe_node_check(program, args)
    if program in {"npx", "bunx"}:
        safe_exec_flags = (
            {"--no-install", "--no", "-q", "--quiet"}
            if program == "npx"
            else {"--bun", "--no-install", "-q", "--quiet"}
        )
        p = 0
        while p < len(args) and args[p] in safe_exec_flags:
            p += 1
        if p >= len(args) or args[p].startswith("-"):
            return False
        tool_exe = args[p]
        if "/" in tool_exe or "\\" in tool_exe:
            return False
        return _is_safe_js_check_tool(tool_exe.lower(), args[p + 1 :])
    if _is_safe_js_check_tool(program, args):
        return True

    # Systems / JVM / Ruby / PHP / Elixir / Gleam / CMake / Make / Shell syntax.
    if program == "cargo":
        if not args:
            return False
        if any(tok.split("=", 1)[0] == "--config" for tok in args):
            return False
        sub = args[0]
        if sub in {"test", "check", "clippy", "build", "nextest", "doc"}:
            return True
        return sub == "fmt" and _has_flag_before_dd(args[1:], frozenset({"--check"}))
    if program == "go":
        if not args or args[0] not in {"test", "vet", "build"}:
            return False
        return not any(tok.split("=", 1)[0] in _GO_UNSAFE_FLAGS for tok in args[1:])
    if program == "gofmt":
        saw_check_flag = False
        for tok in args:
            if tok == "--":
                break
            if tok.startswith("-") and not tok.startswith("--"):
                flags = tok[1:]
                if "w" in flags:
                    return False
                if "l" in flags or "d" in flags:
                    saw_check_flag = True
        return saw_check_flag
    if program == "golangci-lint":
        return bool(args) and args[0] == "run"
    if program == "staticcheck":
        return True
    if program == "swift":
        return bool(args) and args[0] in {"test", "build"}
    if program == "zig":
        if not args:
            return False
        return args[0] in {"test", "build"} or (
            args[0] == "fmt" and _has_flag_before_dd(args[1:], frozenset({"--check"}))
        )
    if program in {"mvn", "mvnw"}:
        return _is_safe_mvn_args(args)
    if program in {"gradle", "gradlew"}:
        return _is_safe_gradle_args(args)
    if program == "dotnet":
        return bool(args) and args[0] in {"test", "build"}
    if program == "bundle":
        if len(args) < 2 or args[0] != "exec":
            return False
        if args[1] in {"rspec", "rubocop", "minitest", "standardrb"}:
            return True
        if args[1] == "rake" and len(args) >= 3 and args[2] == "test":
            return _is_safe_rake_test_args(args[3:])
        return False
    if program in {"rspec", "rubocop", "standardrb"}:
        return True
    if program == "ruby":
        return _is_safe_ruby_check(program, args)
    if program == "php":
        return _is_safe_php_check(program, args)
    if program in {"phpunit", "phpstan", "psalm"}:
        return True
    if program == "composer":
        if not args:
            return False
        if args[0] in _SAFE_COMPOSER_SCRIPTS:
            return True
        return args[0] in {"run", "run-script"} and len(args) >= 2 and args[1] in _SAFE_COMPOSER_SCRIPTS
    if program == "mix":
        if not args:
            return False
        if args[0] in {"test", "compile", "credo", "dialyzer"}:
            return True
        return args[0] == "format" and _has_flag_before_dd(
            args[1:], frozenset({"--check", "--check-formatted"})
        )
    if program == "gleam":
        if not args:
            return False
        return args[0] in {"test", "check", "build"} or (
            args[0] == "format" and _has_flag_before_dd(args[1:], frozenset({"--check"}))
        )
    if program == "ctest":
        return True
    if program == "cmake":
        if len(args) < 2 or args[0] != "--build":
            return False
        if any(a in {"-E", "-P"} for a in args):
            return False
        build_dir = args[1]
        return not (
            build_dir.startswith(("~", "/", "\\")) or ".." in Path(build_dir).parts
        )
    if program == "make":
        return _is_safe_make_args(args)
    if program in {"sh", "bash", "zsh", "dash"}:
        return _is_safe_shell_syntax_check(program, args)
    return False


def _contains_executing_interpreter(tokens: list[str]) -> bool:
    """Detect interpreters that could execute model- or repository-owned code.

    The effective-command pass prevents argument text such as ``echo python``
    from being mistaken for execution while retaining wrapper coverage.
    Version-only invocations and strictly allowlisted test/syntax-check forms
    remain available under auto.
    """

    effective = _effective_shell_tokens(tokens)
    if not effective:
        return False
    program = _program_name(effective[0])
    if effective[0] == "." or program in {"eval", "source"}:
        return True
    if program in _AUTO_INDIRECT_EXECUTORS:
        return True
    if program in {"sed", "awk", "gawk", "mawk", "nawk"}:
        return not PermissionEngine.is_readonly_command(shlex.join(effective))

    if _AUTO_INTERPRETER_NAME.fullmatch(program) is not None:
        remaining = effective[1:]
        if len(remaining) == 1 and remaining[0] in _INERT_INTERPRETER_FLAGS:
            return False
        return not (
            _is_safe_python_check(program, remaining)
            or _is_safe_node_check(program, remaining)
            or _is_safe_bun_check(program, remaining)
            or _is_safe_deno_check(program, remaining)
            or _is_safe_ruby_check(program, remaining)
            or _is_safe_php_check(program, remaining)
            or _is_safe_shell_syntax_check(program, remaining)
        )

    if program == "uvx":
        return not (len(effective) == 2 and effective[1] in _INERT_INTERPRETER_FLAGS)

    if program == "uv" and "run" in effective[1:]:
        run_index = effective.index("run", 1)
        pre_run = effective[1:run_index]
        # Fail closed on `uv tool ... run` and any unrecognized flag/token before `run`.
        if any(tok not in _SAFE_UV_RUN_FLAGS for tok in pre_run):
            return True
        run_args = effective[run_index + 1 :]
        uv_idx = 0
        while uv_idx < len(run_args) and run_args[uv_idx] in _SAFE_UV_RUN_FLAGS:
            uv_idx += 1
        if uv_idx < len(run_args) and run_args[uv_idx] == "--":
            uv_idx += 1
        elif uv_idx < len(run_args) and run_args[uv_idx].startswith("-"):
            return True
        if uv_idx >= len(run_args):
            return False
        target_tokens = run_args[uv_idx:]
        if target_tokens[0].startswith("-") or target_tokens[0].lower().endswith(
            (".py", ".pyw")
        ):
            return True
        return _contains_executing_interpreter(target_tokens)
    return False


_INLINE_ENV_DUMP_RE = re.compile(
    r"\b(?:os\s*\.\s*environ|process\s*\.\s*env|deno\s*\.\s*env|bun\s*\.\s*env)\b"
)


def _is_env_dump(tokens: list[str]) -> bool:
    """Detect commands whose primary effect is printing environment state.

    Only consulted under ``--auto``, where there is no user to approve an
    ask; printenv/bare-env are handled separately by the always-on deny.
    """
    effective = _effective_shell_tokens(tokens)
    if not effective:
        return False

    program = _program_name(effective[0])
    rest = effective[1:]
    if any(fnmatch.fnmatch(part, "/proc/*/environ") for part in rest):
        return True
    if program in {"env", "printenv"}:
        return True
    if program in _ENV_DUMP_PROGRAMS:
        if "-p" in rest:
            return True
        # Bare or flag-only invocations list variables; assignments do not.
        return not rest or all(part.startswith("-") for part in rest)
    if program in _AUTO_ENV_INTERPRETERS or _PYTHON_INTERPRETER_NAME.fullmatch(program) is not None:
        for index, arg in enumerate(rest):
            if arg.startswith("--eval="):
                code = arg.split("=", 1)[1].lower()
            elif arg in {"-c", "-e", "-r", "--eval", "eval"} and index + 1 < len(rest):
                code = rest[index + 1].lower()
            else:
                continue
            if _INLINE_ENV_DUMP_RE.search(code):
                return True
    return False
