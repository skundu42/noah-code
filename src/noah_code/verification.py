"""Observed check results tied to the workspace revision they actually checked."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import shlex
import stat
import subprocess
import threading
import time
import weakref
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from noah_code.redaction import safe_error_message

if TYPE_CHECKING:
    from noah_code.runtime_state import RuntimeStateStore

logger = logging.getLogger(__name__)

# Kept independent of workspace_tools, whose coordinator owns this ledger.
_IGNORED_DIRS = frozenset(
    {
        ".git",
        ".build",
        "_build",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "node_modules",
        "dist",
        "build",
        "target",
        ".next",
        ".nuxt",
        ".turbo",
        ".gradle",
        ".cmake",
        "CMakeFiles",
        "Testing",
        "cmake-build-debug",
        "cmake-build-release",
        ".nox",
        "htmlcov",
        "test-results",
        "playwright-report",
        "__pycache__",
        ".tox",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        ".cursor",
    }
)

_ENV_ASSIGNMENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=.*")
_STANDALONE_CHECKS = frozenset(
    {
        "pytest",
        "unittest",
        "py_compile",
        "compileall",
        "mypy",
        "pyright",
        "basedpyright",
        "tsc",
        "jest",
        "vitest",
        "tox",
        "nox",
        "eslint",
        "phpunit",
        "ctest",
        "rspec",
        "rubocop",
        "standardrb",
    }
)
_JS_PACKAGE_RUNNERS = frozenset({"npm", "pnpm", "yarn", "bun"})
_SUBCOMMAND_RUNNERS = frozenset({"npm", "pnpm", "yarn", "bun", "cargo", "go"})
_CHECK_SUBCOMMANDS = frozenset(
    {"test", "check", "lint", "build", "typecheck", "clippy", "vet"}
)
_JS_EXTRA_CHECK_SUBCOMMANDS = frozenset({"format:check", "fmt:check", "verify"})
_GRADLE_CHECK_TASKS = frozenset(
    {
        "test",
        "check",
        "build",
        "compileJava",
        "compileTestJava",
        "compileKotlin",
        "compileTestKotlin",
        "classes",
        "testClasses",
        "assemble",
        "checkstyleMain",
        "checkstyleTest",
        "spotbugsMain",
        "pmdMain",
        "ktlintCheck",
        "detekt",
        "lint",
    }
)
_GRADLE_TASK_PRIORITY = (
    "check",
    "build",
    "test",
    "compileTestJava",
    "compileJava",
    "compileTestKotlin",
    "compileKotlin",
    "testClasses",
    "classes",
    "assemble",
)
_GRADLE_VALUE_FLAGS = frozenset(
    {
        "-x",
        "--exclude-task",
        "-p",
        "--project-dir",
        "-b",
        "--build-file",
        "-c",
        "--settings-file",
        "-I",
        "--init-script",
        "-g",
        "--gradle-user-home",
        "--console",
        "--warning-mode",
        "--max-workers",
        "--tests",
        "-D",
        "-P",
    }
)
_MVN_CHECK_GOALS = frozenset({"test", "verify", "compile", "test-compile", "check"})
_MVN_GOAL_PRIORITY = ("verify", "test", "test-compile", "compile", "check")
_MVN_VALUE_FLAGS = frozenset(
    {
        "-f",
        "--file",
        "-pl",
        "--projects",
        "-P",
        "--activate-profiles",
        "-s",
        "--settings",
        "-gs",
        "--global-settings",
        "-T",
        "--threads",
        "-l",
        "--log-file",
        "-D",
    }
)
_MAKE_CHECK_TARGETS = _CHECK_SUBCOMMANDS | frozenset({"all", "compile"})
_MAKE_TARGET_PRIORITY = (
    "test",
    "check",
    "all",
    "build",
    "compile",
    "lint",
    "typecheck",
    "clippy",
    "vet",
)
_C_CPP_COMPILER_RE = re.compile(r"^(g\+\+|clang\+\+|gcc|clang|c\+\+|cc)(?:-\d+(?:\.\d+)?)?$")
_C_CPP_VALUE_FLAGS = frozenset(
    {
        "-o",
        "-I",
        "-isystem",
        "-iquote",
        "-idirafter",
        "-L",
        "-l",
        "-D",
        "-U",
        "-x",
        "-include",
        "-imacros",
        "-std",
        "-MF",
        "-MT",
        "-MQ",
        "-target",
        "--target",
        "-arch",
        "-isysroot",
        "--sysroot",
    }
)
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:(?:$|[\\/])")
_NARROW_FILTER_FLAGS = frozenset(
    {
        "-k",
        "-m",
        "--lf",
        "--last-failed",
        "--sw",
        "--stepwise",
        "-t",
        "--testNamePattern",
        "--testPathPattern",
        "--grep",
        "-g",
        "--filter",
        "--test-name-pattern",
        "--test-skip-pattern",
        "--test-only",
        "--test-shard",
        "-run",
        "-R",
        "--tests-regex",
        "-E",
        "--exclude-regex",
        "-I",
        "--tests-information",
        "-L",
        "--label-regex",
        "--tests",
    }
)
_NON_NARROWING_VALUE_FLAGS = frozenset(
    {
        "-c",
        "--config",
        "--config-file",
        "-n",
        "--numprocesses",
        "--maxfail",
        "--tb",
        "--cov",
        "--cov-report",
        "--cov-config",
        "--color",
        "--durations",
        "-o",
        "--override-ini",
        "--rootdir",
        "--basetemp",
        "--import-mode",
        "--junitxml",
        "--log-cli-level",
        "--test-reporter",
        "--test-concurrency",
        "--test-timeout",
        "--test-dir",
        "-C",
        "--build-config",
        "-j",
        "--parallel",
        "--timeout",
        "-timeout",
        "-count",
        "-tags",
    }
)
_SUITE_WIDE_TARGETS = frozenset(
    {"", ".", "./", "...", "./...", "tests", "./tests", "test", "./test", "src", "./src"}
)
_COMPOUND_OPERATORS = frozenset({"&&", ";"})
_IMPLIED_LABELS: dict[str, frozenset[str]] = {
    "gradle check": frozenset(
        {
            "gradle test",
            "gradle compileTestJava",
            "gradle compileJava",
            "gradle compileKotlin",
            "gradle compileTestKotlin",
            "gradle classes",
            "gradle testClasses",
            "javac",
        }
    ),
    "gradle build": frozenset(
        {
            "gradle check",
            "gradle test",
            "gradle compileTestJava",
            "gradle compileJava",
            "gradle compileKotlin",
            "gradle compileTestKotlin",
            "gradle classes",
            "gradle testClasses",
            "gradle assemble",
            "javac",
        }
    ),
    "gradle test": frozenset(
        {
            "gradle compileTestJava",
            "gradle compileJava",
            "gradle compileKotlin",
            "gradle compileTestKotlin",
            "gradle classes",
            "gradle testClasses",
            "javac",
        }
    ),
    "gradle compileTestJava": frozenset({"gradle compileJava", "gradle classes", "javac"}),
    "gradle compileJava": frozenset({"javac"}),
    "gradle classes": frozenset({"gradle compileJava", "javac"}),
    "gradle testClasses": frozenset(
        {"gradle compileTestJava", "gradle compileJava", "gradle classes", "javac"}
    ),
    "mvn verify": frozenset({"mvn test", "mvn test-compile", "mvn compile", "javac"}),
    "mvn test": frozenset({"mvn test-compile", "mvn compile", "javac"}),
    "mvn test-compile": frozenset({"mvn compile", "javac"}),
    "mvn compile": frozenset({"javac"}),
    "cmake build": frozenset({"cmake configure", "g++", "clang++", "gcc", "clang"}),
    "make build": frozenset({"g++", "clang++", "gcc", "clang"}),
    "make all": frozenset({"make build", "g++", "clang++", "gcc", "clang"}),
    "make compile": frozenset({"g++", "clang++", "gcc", "clang"}),
    "make test": frozenset({"make build", "g++", "clang++", "gcc", "clang"}),
    "make check": frozenset({"make build", "g++", "clang++", "gcc", "clang"}),
    "ninja build": frozenset({"g++", "clang++", "gcc", "clang"}),
    "ninja test": frozenset({"ninja build", "g++", "clang++", "gcc", "clang"}),
    "go test": frozenset({"go build"}),
    "cargo test": frozenset({"cargo check", "cargo build"}),
    "cargo nextest": frozenset({"cargo check", "cargo build"}),
    "cargo clippy": frozenset({"cargo check"}),
    "compileall": frozenset({"py_compile"}),
}
_VALIDATION_LANGUAGE_CHECK_LABELS: dict[str, frozenset[str]] = {
    "java": frozenset(
        {
            "gradle compileJava",
            "gradle compileTestJava",
            "gradle test",
            "gradle check",
            "gradle build",
            "gradle classes",
            "gradle testClasses",
            "mvn compile",
            "mvn test-compile",
            "mvn test",
            "mvn verify",
            "mvn check",
            "javac",
        }
    ),
    "c++": frozenset(
        {
            "cmake build",
            "make build",
            "make all",
            "make compile",
            "make test",
            "make check",
            "ninja build",
            "ninja test",
            "ctest",
            "g++",
            "clang++",
        }
    ),
    "c": frozenset(
        {
            "cmake build",
            "make build",
            "make all",
            "make compile",
            "make test",
            "make check",
            "ninja build",
            "ninja test",
            "ctest",
            "gcc",
            "clang",
            "g++",
            "clang++",
        }
    ),
    "python": frozenset(
        {
            "pytest",
            "unittest",
            "mypy",
            "pyright",
            "basedpyright",
            "ty",
            "ruff",
            "py_compile",
            "compileall",
            "tox",
            "nox",
        }
    ),
    "go": frozenset({"go test", "go vet", "go build", "golangci-lint"}),
    "rust": frozenset({"cargo check", "cargo test", "cargo clippy", "cargo build", "cargo nextest"}),
    "typescript": frozenset(
        {
            "tsc",
            "jest",
            "vitest",
            "eslint",
            "biome check",
            "biome lint",
            "biome ci",
            "npm test",
            "npm build",
            "npm check",
            "npm typecheck",
            "npm lint",
            "pnpm test",
            "pnpm build",
            "pnpm check",
            "pnpm typecheck",
            "pnpm lint",
            "yarn test",
            "yarn build",
            "yarn check",
            "yarn typecheck",
            "yarn lint",
            "bun test",
            "bun build",
            "bun check",
            "bun typecheck",
            "deno test",
            "deno check",
            "deno lint",
            "node --test",
        }
    ),
    "javascript": frozenset(
        {
            "jest",
            "vitest",
            "eslint",
            "biome check",
            "biome lint",
            "biome ci",
            "npm test",
            "npm build",
            "npm check",
            "npm lint",
            "pnpm test",
            "pnpm build",
            "pnpm check",
            "pnpm lint",
            "yarn test",
            "yarn build",
            "yarn check",
            "yarn lint",
            "bun test",
            "bun build",
            "bun check",
            "deno test",
            "deno check",
            "deno lint",
            "node --test",
            "node --check",
        }
    ),
    "kotlin": frozenset(
        {
            "gradle compileKotlin",
            "gradle compileTestKotlin",
            "gradle test",
            "gradle check",
            "gradle build",
        }
    ),
    "ruby": frozenset({"rspec", "rubocop", "standardrb", "rake test"}),
    "php": frozenset({"phpunit"}),
    "swift": frozenset({"swift build", "swift test"}),
    "zig": frozenset({"zig build", "zig test"}),
    "c#": frozenset({"dotnet build", "dotnet test"}),
    "elixir": frozenset({"mix compile", "mix test"}),
    "gleam": frozenset({"gleam check", "gleam build", "gleam test"}),
}
_FILE_TARGETED_LABELS = frozenset(
    {"javac", "g++", "clang++", "gcc", "clang", "py_compile", "node --check"}
)
_IGNORED_ARTIFACT_NAMES = frozenset(
    {
        ".coverage",
        "coverage.xml",
        "CMakeCache.txt",
        "cmake_install.cmake",
        "CTestTestfile.cmake",
        "DartConfiguration.tcl",
        "a.out",
    }
)
_IGNORED_ARTIFACT_SUFFIXES = (".class", ".o", ".obj", ".pyc", ".pyo", ".gcda", ".gcno")


def _is_ignored_artifact_name(name: str) -> bool:
    return (
        name in _IGNORED_ARTIFACT_NAMES
        or name.startswith(".coverage.")
        or name.endswith(_IGNORED_ARTIFACT_SUFFIXES)
    )


def _unwrap_single_check_tokens(raw_tokens: list[str]) -> list[str] | None:
    tokens = list(raw_tokens)
    while tokens and _ENV_ASSIGNMENT_RE.fullmatch(tokens[0]):
        tokens.pop(0)
    if not tokens:
        return None
    runner = Path(tokens[0]).name
    if runner == "uv" and tokens[1:2] == ["run"]:
        tokens = tokens[2:]
        while tokens and tokens[0] in {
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
        }:
            tokens.pop(0)
        if tokens[:1] == ["--"]:
            tokens.pop(0)
    elif runner in {"poetry", "pdm", "hatch"} and tokens[1:2] == ["run"]:
        tokens = tokens[2:]
        while tokens and tokens[0] in {"-q", "--quiet"}:
            tokens.pop(0)
    elif runner == "bundle" and tokens[1:2] == ["exec"]:
        tokens = tokens[2:]
    elif runner == "npx":
        tokens = tokens[1:]
        while tokens and tokens[0] in {"--no-install", "--no", "-q", "--quiet", "-y", "--yes"}:
            tokens.pop(0)
    elif runner == "bunx":
        tokens = tokens[1:]
        while tokens and tokens[0] in {"--bun", "--no-install", "-q", "--quiet", "-y", "--yes"}:
            tokens.pop(0)
    if tokens and re.fullmatch(r"python(?:3(?:\.\d+)?)?", Path(tokens[0]).name):
        tokens = tokens[1:]
        # Interpreter switches with no operand may precede -m. Do not skip
        # arbitrary options: -c, -W, and -X can consume the following token.
        while tokens and re.fullmatch(r"-[BIEsSPOubq]+", tokens[0]):
            tokens.pop(0)
        if tokens[:1] != ["-m"]:
            return None
        tokens = tokens[1:]
    if not tokens or any(
        token.split("=", 1)[0]
        in {
            "--help",
            "-h",
            "--version",
            "-V",
            "--collect-only",
            "--co",
        }
        for token in tokens
    ):
        return None
    return tokens


def _has_flag_before_dd(args: list[str], flags: frozenset[str]) -> bool:
    for tok in args:
        if tok == "--":
            return False
        if tok in flags:
            return True
    return False


def _safe_relative_cd_target(segment: list[str]) -> str | None:
    if not segment or segment[0] != "cd":
        return None
    if len(segment) == 2:
        target = segment[1]
        if target.startswith("-"):
            return None
    elif len(segment) == 3 and segment[1] == "--":
        target = segment[2]
    else:
        return None
    if not target or target == "-":
        return None
    if target.startswith(("~", "/", "\\")) or _WINDOWS_DRIVE_RE.match(target):
        return None
    if ".." in Path(target).parts or ".." in target.replace("\\", "/").split("/"):
        return None
    return target


def _is_safe_relative_dir(target: str) -> bool:
    if not target or target == "-":
        return False
    if target.startswith(("~", "/", "\\")) or _WINDOWS_DRIVE_RE.match(target):
        return False
    return not (".." in Path(target).parts or ".." in target.replace("\\", "/").split("/"))


def _gradle_label(args: list[str]) -> str | None:
    matched: list[str] = []
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok == "--":
            break
        flag = tok.split("=", 1)[0]
        if flag in _GRADLE_VALUE_FLAGS:
            idx += 1 if "=" in tok else 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        task = tok.rsplit(":", 1)[-1]
        if task == "clean":
            idx += 1
            continue
        if task in _GRADLE_CHECK_TASKS:
            matched.append(task)
            idx += 1
            continue
        return None
    if not matched:
        return None
    for preferred in _GRADLE_TASK_PRIORITY:
        if preferred in matched:
            return f"gradle {preferred}"
    return f"gradle {matched[-1]}"


def _mvn_label(args: list[str]) -> str | None:
    matched: list[str] = []
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok == "--":
            break
        flag = tok.split("=", 1)[0]
        if flag in _MVN_VALUE_FLAGS:
            idx += 1 if "=" in tok else 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        if tok == "clean":
            idx += 1
            continue
        if tok in _MVN_CHECK_GOALS:
            matched.append(tok)
            idx += 1
            continue
        return None
    if not matched:
        return None
    for preferred in _MVN_GOAL_PRIORITY:
        if preferred in matched:
            return f"mvn {preferred}"
    return f"mvn {matched[-1]}"


def _cmake_label(args: list[str]) -> str | None:
    if not args:
        return None
    for tok in args:
        flag = tok.split("=", 1)[0]
        if flag in {
            "-E",
            "-P",
            "--install",
            "--open",
            "--system-information",
            "--help-full",
            "--help-command",
            "--help-module",
            "--help-policy",
            "--help-property",
            "--help-variable",
        }:
            return None
    for idx, tok in enumerate(args):
        if tok == "--build":
            if idx + 1 >= len(args) or not args[idx + 1] or args[idx + 1].startswith("-"):
                return None
            return "cmake build"
        if tok.startswith("--build="):
            build_dir = tok.split("=", 1)[1]
            return "cmake build" if build_dir else None
    # Recognize safe configure invocations (e.g. `cmake -B build`, `cmake -S . -B build`, `cmake ..`).
    if any(tok in {"-B", "-S"} or tok.startswith(("-B", "-S")) for tok in args) or any(
        not tok.startswith("-") for tok in args
    ):
        return "cmake configure"
    return None


def _make_label(args: list[str]) -> str | None:
    targets: list[str] = []
    saw_clean = False
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok in {"-n", "--just-print", "--dry-run", "--recon"}:
            return None
        if tok.startswith("--directory="):
            if not _is_safe_relative_dir(tok.split("=", 1)[1]):
                return None
            idx += 1
            continue
        if tok.startswith(("--file=", "--makefile=")):
            if not _is_safe_relative_dir(tok.split("=", 1)[1]):
                return None
            idx += 1
            continue
        if tok in {"-C", "--directory", "-f", "--file", "--makefile"}:
            if idx + 1 >= len(args) or not _is_safe_relative_dir(args[idx + 1]):
                return None
            idx += 2
            continue
        if tok in {"-j", "--jobs", "-l", "--load-average"}:
            if idx + 1 < len(args) and re.fullmatch(r"\d+(?:\.\d+)?", args[idx + 1]):
                idx += 2
            else:
                idx += 1
            continue
        if "=" in tok and not tok.startswith("-"):
            return None
        if tok.startswith("-"):
            idx += 1
            continue
        if tok == "clean":
            saw_clean = True
            idx += 1
            continue
        if tok in _MAKE_CHECK_TARGETS:
            targets.append(tok)
            idx += 1
            continue
        return None
    if not targets:
        return None if saw_clean else "make build"
    for preferred in _MAKE_TARGET_PRIORITY:
        if preferred in targets:
            return f"make {preferred}"
    return f"make {targets[-1]}"


def _ninja_label(args: list[str]) -> str | None:
    targets: list[str] = []
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok in {"-n", "--dry-run", "-t"} or tok.startswith("-t"):
            return None
        if tok == "-C":
            if idx + 1 >= len(args) or not _is_safe_relative_dir(args[idx + 1]):
                return None
            idx += 2
            continue
        if tok in {"-j", "-k", "-l", "-f", "-d", "-w"}:
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        if tok in _MAKE_CHECK_TARGETS:
            targets.append(tok)
            idx += 1
            continue
        return None
    if not targets:
        return "ninja build"
    if "test" in targets:
        return "ninja test"
    return "ninja build"


def _c_cpp_compiler_label(executable: str, args: list[str]) -> str | None:
    match = _C_CPP_COMPILER_RE.fullmatch(executable)
    if match is None:
        return None
    if not args:
        return None
    base = match.group(1)
    normalized = {"c++": "g++", "cc": "gcc"}.get(base, base)
    saw_input = False
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok in {"-E", "-M", "-MM", "-dumpversion", "-dumpmachine", "-dumpfullversion"}:
            return None
        if tok == "-":
            saw_input = True
            idx += 1
            continue
        if tok in _C_CPP_VALUE_FLAGS:
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        saw_input = True
        idx += 1
    return normalized if saw_input else None


def _label_for_tokens(tokens: list[str]) -> str | None:
    if not tokens:
        return None
    executable = Path(tokens[0]).name
    if executable in _STANDALONE_CHECKS:
        return executable
    if executable == "ruff":
        if tokens[1:2] == ["check"]:
            return "ruff"
        if tokens[1:2] == ["format"] and _has_flag_before_dd(tokens[2:], frozenset({"--check"})):
            return "ruff format"
        return None
    if executable == "ty":
        if tokens[1:2] == ["check"]:
            return "ty"
        return None
    if executable == "biome" and len(tokens) >= 2 and tokens[1] in {"check", "lint", "ci"}:
        return f"biome {tokens[1]}"
    if executable == "golangci-lint" and tokens[1:2] == ["run"]:
        return "golangci-lint"
    if executable in {"gradle", "gradlew"}:
        return _gradle_label(tokens[1:])
    if executable in {"mvn", "mvnw"}:
        return _mvn_label(tokens[1:])
    if executable == "javac":
        if not tokens[1:] or any(
            tok in {"-help", "--help", "-version", "--version", "-fullversion"}
            for tok in tokens[1:]
        ):
            return None
        return "javac"
    if executable == "cmake":
        return _cmake_label(tokens[1:])
    if executable in {"make", "gmake"}:
        return _make_label(tokens[1:])
    if executable == "ninja":
        return _ninja_label(tokens[1:])
    compiler_label = _c_cpp_compiler_label(executable, tokens[1:])
    if compiler_label is not None:
        return compiler_label
    if executable == "deno":
        if any(
            part.lower().startswith(("http://", "https://", "data:", "npm:", "jsr:", "file:"))
            for tok in tokens[1:]
            for part in (tok, *(tok.split("=", 1)[1:] if "=" in tok else ()))
        ):
            return None
        if len(tokens) >= 2 and tokens[1] in {"test", "check", "lint"}:
            return f"deno {tokens[1]}"
        if tokens[1:2] == ["fmt"] and _has_flag_before_dd(tokens[2:], frozenset({"--check"})):
            return "deno fmt"
        return None
    if executable in {"node", "nodejs"}:
        if any(a.split("=", 1)[0] in {"-e", "--eval", "-p", "--print"} for a in tokens[1:]):
            return None
        for arg in tokens[1:]:
            if arg == "--test":
                return "node --test"
            if arg in {"--check", "-c"}:
                return "node --check"
            if arg in {"--experimental-strip-types", "--no-warnings", "--enable-source-maps"}:
                continue
            return None
        return None
    if executable == "swift":
        if len(tokens) >= 2 and tokens[1] in {"test", "build"}:
            return f"swift {tokens[1]}"
        return None
    if executable == "zig":
        if len(tokens) >= 2 and tokens[1] in {"test", "build"}:
            return f"zig {tokens[1]}"
        if tokens[1:2] == ["fmt"] and _has_flag_before_dd(tokens[2:], frozenset({"--check"})):
            return "zig fmt"
        return None
    if executable == "dotnet":
        if len(tokens) >= 2 and tokens[1] in {"test", "build"}:
            return f"dotnet {tokens[1]}"
        return None
    if executable == "mix":
        if len(tokens) >= 2 and tokens[1] in {"test", "compile", "credo", "dialyzer"}:
            return f"mix {tokens[1]}"
        if tokens[1:2] == ["format"] and _has_flag_before_dd(
            tokens[2:], frozenset({"--check", "--check-formatted"})
        ):
            return "mix format"
        return None
    if executable == "gleam":
        if len(tokens) >= 2 and tokens[1] in {"test", "check", "build"}:
            return f"gleam {tokens[1]}"
        if tokens[1:2] == ["format"] and _has_flag_before_dd(tokens[2:], frozenset({"--check"})):
            return "gleam format"
        return None
    if executable == "rake":
        if tokens[1:2] == ["test"] and all(
            tok.startswith("-") or ("=" in tok and tok.split("=", 1)[0] in {"TEST", "TESTOPTS"})
            for tok in tokens[2:]
        ):
            return "rake test"
        return None
    if executable == "cargo":
        if tokens[1:2] == ["fmt"] and _has_flag_before_dd(tokens[2:], frozenset({"--check"})):
            return "cargo fmt"
        if tokens[1:2] == ["nextest"]:
            return "cargo nextest"
    if executable in _SUBCOMMAND_RUNNERS:
        arguments = tokens[1:]
        if executable in _JS_PACKAGE_RUNNERS and arguments[:1] == ["run"]:
            arguments = arguments[1:]
        allowed = (
            _CHECK_SUBCOMMANDS | _JS_EXTRA_CHECK_SUBCOMMANDS
            if executable in _JS_PACKAGE_RUNNERS
            else _CHECK_SUBCOMMANDS
        )
        if arguments and arguments[0] in allowed:
            return f"{executable} {arguments[0]}"
    return None


def _split_check_segments_with_scope(command: str) -> tuple[list[list[str]], list[str], bool] | None:
    """Split a single or compound (``&&`` / ``;``) verification command safely."""

    if any(char in command for char in "\n\r`$"):
        return None
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return None
    if not tokens:
        return None

    segments: list[list[str]] = []
    operators: list[str] = []
    current: list[str] = []
    for token in tokens:
        if token in _COMPOUND_OPERATORS:
            if not current:
                return None
            segments.append(current)
            operators.append(token)
            current = []
            continue
        if set(token) <= set(";|&<>()"):
            return None
        current.append(token)
    if not current:
        return None
    segments.append(current)

    narrowed_by_cd = False
    while len(segments) > 1 and operators[0] == "&&":
        cd_target = _safe_relative_cd_target(segments[0])
        if cd_target is None:
            break
        if cd_target not in {".", "./"}:
            narrowed_by_cd = True
        segments.pop(0)
        operators.pop(0)

    unwrapped: list[list[str]] = []
    for segment in segments:
        cleaned = _unwrap_single_check_tokens(segment)
        if not cleaned:
            return None
        unwrapped.append(cleaned)
    return unwrapped, operators, narrowed_by_cd


def _split_check_segments(command: str) -> tuple[list[list[str]], list[str]] | None:
    parsed = _split_check_segments_with_scope(command)
    if parsed is None:
        return None
    segments, operators, _narrowed = parsed
    return segments, operators


def _unwrap_check_tokens(command: str) -> list[str] | None:
    """Parse check tokens for a single or compound (``&&`` / ``;``) verification command."""

    parsed = _split_check_segments(command)
    if parsed is None:
        return None
    segments, operators = parsed
    if len(segments) == 1:
        return segments[0]
    # Every segment in a compound command must be a recognized verification check
    # so trailing commands like `pytest; true` cannot mask check exit status.
    if any(_label_for_tokens(segment) is None for segment in segments):
        return None
    flattened: list[str] = []
    for index, segment in enumerate(segments):
        if index > 0:
            flattened.append(operators[index - 1])
        flattened.extend(segment)
    return flattened


def check_label(command: str) -> str | None:
    """Recognize a single or compound check command whose exit status is attributable."""
    parsed = _split_check_segments(command)
    if parsed is None:
        return None
    segments, operators = parsed
    labels: list[str] = []
    for segment in segments:
        label = _label_for_tokens(segment)
        if label is None:
            return None
        labels.append(label)
    if len(labels) == 1:
        return labels[0]
    unique_labels = list(dict.fromkeys(labels))
    if len(unique_labels) == 1:
        return unique_labels[0]
    joiner = "; " if ";" in operators else " && "
    return joiner.join(unique_labels)


def _is_suite_wide_tokens(tokens: list[str]) -> bool:
    if not tokens:
        return False
    executable = Path(tokens[0]).name
    args = list(tokens[1:])
    _strip_first = {
        "ruff": {"check", "format"},
        "ty": {"check"},
        "biome": {"check", "lint", "ci"},
        "golangci-lint": {"run"},
        "deno": {"test", "check", "lint", "fmt"},
        "vitest": {"run"},
        "swift": {"test", "build"},
        "zig": {"test", "build", "fmt"},
        "dotnet": {"test", "build"},
        "mix": {"test", "compile", "credo", "dialyzer", "format"},
        "gleam": {"test", "check", "build", "format"},
        "rake": {"test"},
        "cargo": {"fmt", "nextest"},
    }
    if executable in _strip_first and args and args[0] in _strip_first[executable]:
        first = args[0]
        args = args[1:]
        if executable == "cargo" and first == "nextest" and args[:1] == ["run"]:
            args = args[1:]
    elif executable in {"gradle", "gradlew"}:
        idx = 0
        while idx < len(args):
            tok = args[idx]
            if tok == "--":
                break
            flag = tok.split("=", 1)[0]
            if flag in {"-x", "--exclude-task", "--tests"}:
                return False
            if flag in {"-p", "--project-dir"}:
                val = (
                    tok.split("=", 1)[1]
                    if "=" in tok
                    else (args[idx + 1] if idx + 1 < len(args) else "")
                )
                if val.rstrip("/") not in {"", "."}:
                    return False
                idx += 1 if "=" in tok else 2
                continue
            if flag in _GRADLE_VALUE_FLAGS:
                idx += 1 if "=" in tok else 2
                continue
            if tok.startswith("-"):
                idx += 1
                continue
            if ":" in tok:
                return False
            idx += 1
        return True
    elif executable in {"mvn", "mvnw"}:
        idx = 0
        while idx < len(args):
            tok = args[idx]
            if tok == "--":
                break
            flag = tok.split("=", 1)[0]
            if flag in {"-pl", "--projects"}:
                return False
            if tok.startswith(("-Dtest=", "-Dit.test=", "-DskipTests", "-Dmaven.test.skip")):
                return False
            if flag in {"-f", "--file"}:
                val = (
                    tok.split("=", 1)[1]
                    if "=" in tok
                    else (args[idx + 1] if idx + 1 < len(args) else "")
                )
                if val not in {"pom.xml", "./pom.xml"}:
                    return False
                idx += 1 if "=" in tok else 2
                continue
            if flag in _MVN_VALUE_FLAGS:
                idx += 1 if "=" in tok else 2
                continue
            idx += 1
        return True
    elif (
        executable in {"javac", "py_compile"}
        or _C_CPP_COMPILER_RE.fullmatch(executable)
        or (executable in {"node", "nodejs"} and any(arg in {"--check", "-c"} for arg in args))
    ):
        return False
    elif executable == "cmake":
        idx = 0
        while idx < len(args):
            tok = args[idx]
            if tok in {"--target", "-t"}:
                target = args[idx + 1] if idx + 1 < len(args) else ""
                if target not in {"all", "test"}:
                    return False
                idx += 2
                continue
            if tok.startswith("--target=") and tok.split("=", 1)[1] not in {"all", "test"}:
                return False
            idx += 1
        return True
    elif executable in {"make", "gmake", "ninja"}:
        idx = 0
        while idx < len(args):
            tok = args[idx]
            if tok in {"-C", "--directory"}:
                val = args[idx + 1] if idx + 1 < len(args) else ""
                if val.rstrip("/") not in {"", ".", "build"}:
                    return False
                idx += 2
                continue
            if tok.startswith("--directory="):
                val = tok.split("=", 1)[1]
                if val.rstrip("/") not in {"", ".", "build"}:
                    return False
            idx += 1
        return True
    elif executable in _SUBCOMMAND_RUNNERS:
        if executable in _JS_PACKAGE_RUNNERS and args[:1] == ["run"]:
            args = args[1:]
        allowed = (
            _CHECK_SUBCOMMANDS | _JS_EXTRA_CHECK_SUBCOMMANDS
            if executable in _JS_PACKAGE_RUNNERS
            else _CHECK_SUBCOMMANDS
        )
        if args and args[0] in allowed:
            args = args[1:]
    elif executable == "unittest" and args[:1] == ["discover"]:
        idx = 1
        while idx < len(args):
            tok = args[idx]
            flag = tok.split("=", 1)[0]
            if flag == "-k":
                return False
            if flag in {"-s", "--start-directory"}:
                val = (
                    tok.split("=", 1)[1]
                    if "=" in tok
                    else (args[idx + 1] if idx + 1 < len(args) else "")
                )
                if val.rstrip("/") not in _SUITE_WIDE_TARGETS:
                    return False
                idx += 1 if "=" in tok else 2
                continue
            if flag in {"-p", "--pattern"}:
                val = (
                    tok.split("=", 1)[1]
                    if "=" in tok
                    else (args[idx + 1] if idx + 1 < len(args) else "")
                )
                if "*" not in val and "?" not in val:
                    return False
                idx += 1 if "=" in tok else 2
                continue
            if flag in {"-t", "--top-level-directory"}:
                idx += 1 if "=" in tok else 2
                continue
            if not tok.startswith("-") and tok.rstrip("/") not in _SUITE_WIDE_TARGETS:
                return False
            idx += 1
        return True

    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok == "--":
            idx += 1
            while idx < len(args):
                pos = args[idx]
                if "::" in pos or pos.rstrip("/") not in _SUITE_WIDE_TARGETS:
                    return False
                idx += 1
            break
        flag = tok.split("=", 1)[0]
        if flag in _NARROW_FILTER_FLAGS:
            return False
        if flag in _NON_NARROWING_VALUE_FLAGS and "=" not in tok:
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        if "::" in tok or tok.rstrip("/") not in _SUITE_WIDE_TARGETS:
            return False
        idx += 1
    return True


def _is_suite_wide_check(command: str) -> bool:
    """Return True when a check command covers the suite rather than a narrow filter/path."""
    parsed = _split_check_segments_with_scope(command)
    if parsed is None:
        return False
    segments, _operators, narrowed_by_cd = parsed
    if narrowed_by_cd:
        return False
    return all(
        _label_for_tokens(segment) is not None and _is_suite_wide_tokens(segment)
        for segment in segments
    )


def _split_label_parts(label: str) -> list[str]:
    if " && " in label:
        return [part.strip() for part in label.split(" && ") if part.strip()]
    if "; " in label:
        return [part.strip() for part in label.split("; ") if part.strip()]
    return [label]


def _verified_label_scopes(command: str) -> dict[str, bool]:
    """Map each guaranteed-passing label in ``command`` to whether it was suite-wide."""
    parsed = _split_check_segments_with_scope(command)
    if parsed is None:
        return {}
    segments, operators, narrowed_by_cd = parsed
    scopes: dict[str, bool] = {}
    # For `&&` chains, exit code 0 proves every segment succeeded.
    # For `;` chains, exit code 0 only guarantees the final segment succeeded.
    guaranteed = segments if ";" not in operators else segments[-1:]
    for segment in guaranteed:
        label = _label_for_tokens(segment)
        if label is not None:
            is_wide = not narrowed_by_cd and _is_suite_wide_tokens(segment)
            scopes[label] = scopes.get(label, False) or is_wide
            if is_wide:
                for implied in _IMPLIED_LABELS.get(label, ()):
                    scopes[implied] = True
    combined = check_label(command)
    if combined is not None:
        scopes[combined] = scopes.get(combined, False) or _is_suite_wide_check(command)
    return scopes


def _resolve_local_git_dir(root: Path) -> Path | None:
    git_entry = root / ".git"
    try:
        info = git_entry.lstat()
    except OSError:
        return None
    if stat.S_ISDIR(info.st_mode):
        return git_entry
    if stat.S_ISREG(info.st_mode):
        try:
            text = git_entry.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return None
        if text.startswith("gitdir:"):
            raw = text[len("gitdir:") :].strip()
            candidate = Path(raw)
            if not candidate.is_absolute():
                candidate = (root / candidate).resolve()
            if candidate.is_dir():
                return candidate
    return None


def _hash_git_head_and_index(digest: Any, git_dir: Path) -> None:
    common_dir = git_dir
    commondir_file = git_dir / "commondir"
    if commondir_file.is_file():
        try:
            rel_common = commondir_file.read_text(encoding="utf-8", errors="replace").strip()
            if rel_common:
                candidate = Path(rel_common)
                common_dir = candidate if candidate.is_absolute() else (git_dir / candidate).resolve()
        except OSError:
            pass

    head_path = git_dir / "HEAD"
    try:
        head_raw = head_path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        head_raw = "missing-head"
    digest.update(b"HEAD\0")
    digest.update(head_raw.encode("utf-8", errors="surrogateescape"))
    digest.update(b"\0")

    if head_raw.startswith("ref:"):
        ref_rel = head_raw[len("ref:") :].strip()
        ref_value = "missing-ref"
        for base in (git_dir, common_dir):
            ref_file = base / ref_rel
            if ref_file.is_file():
                try:
                    ref_value = ref_file.read_text(encoding="utf-8", errors="replace").strip()
                    break
                except OSError:
                    pass
        digest.update(b"REF\0")
        digest.update(ref_value.encode("utf-8", errors="surrogateescape"))
        digest.update(b"\0")
        packed = common_dir / "packed-refs"
        try:
            pstat = packed.lstat()
            packed_entry: Any = (pstat.st_size, pstat.st_mtime_ns, pstat.st_ino)
        except OSError:
            packed_entry = "no-packed-refs"
        digest.update(repr(packed_entry).encode("utf-8"))
        digest.update(b"\0")

    index_path = git_dir / "index"
    try:
        istat = index_path.lstat()
        index_entry: Any = (
            "index",
            istat.st_size,
            istat.st_mtime_ns,
            istat.st_ctime_ns,
            istat.st_ino,
        )
    except OSError:
        index_entry = ("index", "missing")
    digest.update(repr(index_entry).encode("utf-8"))
    digest.update(b"\0")


@dataclass
class CheckRecord:
    command: str
    label: str
    source: str
    started_at: float
    start_revision: str | None
    cwd: str | None = None
    returncode: int | None = None
    finished_at: float | None = None
    end_revision: str | None = None


@dataclass
class ValidationIssue:
    path: str
    language: str
    message: str
    recorded_at: float
    revision: str | None = None
    source: str = "syntax"


_ACTIVE_LEDGERS_LOCK = threading.Lock()
_ACTIVE_LEDGERS: weakref.WeakSet[CheckLedger] = weakref.WeakSet()


def _check_covers_validation_issue(command: str, issue: ValidationIssue) -> bool:
    """Return True when a passing ``command`` verifies ``issue``'s language/file."""
    lang = issue.language.strip().lower()
    allowed_labels = _VALIDATION_LANGUAGE_CHECK_LABELS.get(lang)
    if not allowed_labels:
        return False
    scopes = _verified_label_scopes(command)
    if not scopes:
        return False
    issue_name = Path(issue.path).name
    for label, is_wide in scopes.items():
        if label not in allowed_labels:
            continue
        if is_wide and label not in _FILE_TARGETED_LABELS:
            return True
        if issue.path in command or (issue_name and issue_name in command):
            return True
    return False


def notify_validation_error(
    resolved: Path, *, language: str, message: str, source: str = "syntax"
) -> None:
    """Record a syntax/compile validation error on any active ledger owning ``resolved``."""
    if not resolved.is_absolute():
        return
    try:
        target = resolved.resolve()
    except OSError:
        target = resolved
    with _ACTIVE_LEDGERS_LOCK:
        ledgers = list(_ACTIVE_LEDGERS)
    for ledger in ledgers:
        if target.is_relative_to(ledger.root):
            ledger.record_validation_error_sync(
                target, language=language, message=message, source=source
            )


def notify_validation_passed(resolved: Path) -> None:
    """Clear any recorded validation error for ``resolved`` on owning active ledgers."""
    if not resolved.is_absolute():
        return
    try:
        target = resolved.resolve()
    except OSError:
        target = resolved
    with _ACTIVE_LEDGERS_LOCK:
        ledgers = list(_ACTIVE_LEDGERS)
    for ledger in ledgers:
        if target.is_relative_to(ledger.root):
            ledger.clear_validation_error_sync(target)


class CheckLedger:
    """A bounded ledger shared by every agent operating on one checkout."""

    _unwrap_check_tokens = staticmethod(_unwrap_check_tokens)

    def __init__(self, root: Path, runtime: RuntimeStateStore | None = None) -> None:
        self.root = root.resolve()
        self.runtime = runtime
        self._lock = asyncio.Lock()
        self._validation_lock = threading.Lock()
        self._records: deque[CheckRecord] = deque(maxlen=512)
        self._validation_issues: dict[str, ValidationIssue] = {}
        with _ACTIVE_LEDGERS_LOCK:
            _ACTIVE_LEDGERS.add(self)
        if runtime is not None:
            try:
                for row in runtime.get_state("verification_checks", [])[-512:]:
                    record = CheckRecord(**row)
                    if (
                        not all(
                            isinstance(value, str)
                            for value in (record.command, record.label, record.source)
                        )
                        or (record.cwd is not None and not isinstance(record.cwd, str))
                        or not isinstance(record.started_at, (int, float))
                        or (
                            record.finished_at is not None
                            and not isinstance(record.finished_at, (int, float))
                        )
                        or (
                            record.returncode is not None and not isinstance(record.returncode, int)
                        )
                        or any(
                            value is not None and not isinstance(value, str)
                            for value in (record.start_revision, record.end_revision)
                        )
                    ):
                        raise ValueError("invalid verification record")
                    record.command = safe_error_message(record.command, limit=4000)
                    record.source = safe_error_message(record.source, limit=256)
                    if record.finished_at is None:
                        record.finished_at = time.time()
                        record.returncode = None
                    self._records.append(record)
            except Exception as exc:  # Stored evidence must never prevent running tools.
                self._records.clear()
                logger.warning("Could not load verification checks (%s)", type(exc).__name__)
            try:
                raw_issues = runtime.get_state("verification_validation_issues", [])
                if isinstance(raw_issues, list):
                    for row in raw_issues[-128:]:
                        if not isinstance(row, dict):
                            continue
                        issue = ValidationIssue(**row)
                        if (
                            all(
                                isinstance(v, str)
                                for v in (issue.path, issue.language, issue.message, issue.source)
                            )
                            and isinstance(issue.recorded_at, (int, float))
                            and (issue.revision is None or isinstance(issue.revision, str))
                        ):
                            issue.message = safe_error_message(issue.message, limit=400)
                            issue.source = safe_error_message(issue.source, limit=256)
                            self._validation_issues[issue.path] = issue
            except Exception as exc:
                self._validation_issues.clear()
                logger.warning(
                    "Could not load verification validation issues (%s)", type(exc).__name__
                )

    def _hash_paths(self, digest: Any, paths: set[str], *, repository: bool) -> bool:
        for relative in sorted(paths):
            path = self.root / relative
            if Path(relative).is_absolute() or ".." in Path(relative).parts:
                return False
            if self.runtime is not None and path.is_relative_to(self.runtime.session_path):
                continue
            # lstat on a leaf still follows its parents; reject symlinked parents first.
            parent = self.root
            for component in Path(relative).parts[:-1]:
                parent /= component
                if parent.is_symlink():
                    return False
            try:
                metadata = path.lstat()
            except FileNotFoundError:
                entry: Any = (relative, "missing")
            else:
                if stat.S_ISDIR(metadata.st_mode) and repository:
                    # Gitlinks (submodules) appear as directory entries in git output.
                    entry = (
                        relative,
                        "gitlink",
                        metadata.st_mode,
                        metadata.st_mtime_ns,
                        metadata.st_ino,
                    )
                elif (
                    stat.S_ISFIFO(metadata.st_mode)
                    or stat.S_ISSOCK(metadata.st_mode)
                    or stat.S_ISCHR(metadata.st_mode)
                    or stat.S_ISBLK(metadata.st_mode)
                ):
                    # Special files cannot hold workspace source edits; skip them.
                    continue
                elif not (stat.S_ISREG(metadata.st_mode) or stat.S_ISLNK(metadata.st_mode)):
                    return False
                else:
                    entry = (
                        relative,
                        metadata.st_mode,
                        metadata.st_size,
                        metadata.st_mtime_ns,
                        metadata.st_ctime_ns,
                        metadata.st_dev,
                        metadata.st_ino,
                        metadata.st_uid,
                        metadata.st_gid,
                        os.readlink(path) if stat.S_ISLNK(metadata.st_mode) else None,
                    )
            digest.update(repr(entry).encode("utf-8", errors="surrogateescape"))
            digest.update(b"\0")
        return True

    def _fingerprint_git_fast(self, git_dir: Path, env: dict[str, str]) -> str | None:
        """O(dirty_files) fingerprint using git index/HEAD + ``git status --porcelain``."""

        status_proc = subprocess.run(
            ["git", "status", "--porcelain=v1", "-z", "--untracked-files=normal"],
            cwd=self.root,
            env=env,
            capture_output=True,
            timeout=5,
            check=False,
        )
        if status_proc.returncode != 0:
            return None

        digest = hashlib.sha256()
        digest.update(b"git-fast-v1\0")
        _hash_git_head_and_index(digest, git_dir)

        tracked_statuses: list[tuple[str, str]] = []
        dirty_paths: set[str] = set()
        tokens = status_proc.stdout.split(b"\0")
        idx = 0
        total = len(tokens)
        while idx < total:
            raw_row = tokens[idx]
            idx += 1
            if not raw_row:
                continue
            if len(raw_row) < 4 or raw_row[2:3] != b" ":
                return None
            status_xy = raw_row[:2].decode("ascii", errors="replace")
            relative = os.fsdecode(raw_row[3:])

            if status_xy == "??":
                rel_clean = relative.rstrip("/")
                if not rel_clean:
                    continue
                rel_path = Path(rel_clean)
                if rel_path.is_absolute() or ".." in rel_path.parts:
                    return None
                if any(part in _IGNORED_DIRS for part in rel_path.parts):
                    continue
                candidate = self.root / rel_clean
                if self.runtime is not None and candidate.is_relative_to(self.runtime.session_path):
                    continue
                try:
                    cinfo = candidate.lstat()
                except FileNotFoundError:
                    continue
                if stat.S_ISLNK(cinfo.st_mode):
                    if not _is_ignored_artifact_name(rel_path.name):
                        dirty_paths.add(rel_clean)
                elif stat.S_ISDIR(cinfo.st_mode):
                    for directory, dirs, files in os.walk(
                        candidate, followlinks=False, onerror=_raise
                    ):
                        folder = Path(directory)
                        dirs[:] = [
                            name
                            for name in dirs
                            if name not in _IGNORED_DIRS
                            and not (
                                self.runtime is not None
                                and (folder / name).is_relative_to(self.runtime.session_path)
                            )
                        ]
                        for name in dirs[:]:
                            if (folder / name).is_symlink():
                                files.append(name)
                                dirs.remove(name)
                        for name in files:
                            if _is_ignored_artifact_name(name):
                                continue
                            dirty_paths.add(str((folder / name).relative_to(self.root)))
                else:
                    if not _is_ignored_artifact_name(rel_path.name):
                        dirty_paths.add(rel_clean)
                continue

            tracked_statuses.append((status_xy, relative))
            dirty_paths.add(relative)
            if (
                (status_xy[0] in {"R", "C"} or status_xy[1] in {"R", "C"})
                and idx < total
                and tokens[idx]
            ):
                orig = os.fsdecode(tokens[idx])
                idx += 1
                tracked_statuses.append((f"{status_xy}:orig", orig))
                dirty_paths.add(orig)

        for status_xy, relative in sorted(tracked_statuses):
            digest.update(
                repr(("status", status_xy, relative)).encode("utf-8", errors="surrogateescape")
            )
            digest.update(b"\0")

        if not self._hash_paths(digest, dirty_paths, repository=True):
            return None
        return digest.hexdigest()

    def _fingerprint(self) -> str | None:
        # Metadata, not content hashes; ignored untracked files are outside
        # this evidence scope. Add content hashing if metadata-preserving edits matter.
        try:
            env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
            local_git_dir = _resolve_local_git_dir(self.root)
            if local_git_dir is not None:
                return self._fingerprint_git_fast(local_git_dir, env)

            repository = False
            for parent in self.root.parents:
                try:
                    (parent / ".git").lstat()
                except OSError:
                    continue
                repository = True
                break
            if repository:
                listed = subprocess.run(
                    ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-t", "-z"],
                    cwd=self.root,
                    env=env,
                    capture_output=True,
                    timeout=5,
                    check=False,
                )
                if listed.returncode:
                    return None
                paths = set()
                for listed_row in listed.stdout.split(b"\0"):
                    if not listed_row:
                        continue
                    if len(listed_row) < 3 or listed_row[1:2] != b" ":
                        return None
                    relative = os.fsdecode(listed_row[2:])
                    # -t distinguishes untracked outputs (?) from index entries.
                    # Always include tracked files, even under generated dirs.
                    if listed_row[:1] == b"?":
                        rel_path = Path(relative)
                        if (
                            any(part in _IGNORED_DIRS for part in rel_path.parts[:-1])
                            or _is_ignored_artifact_name(rel_path.name)
                        ):
                            continue
                    paths.add(relative)
            else:
                paths = set()
                for directory, dirs, files in os.walk(self.root, followlinks=False, onerror=_raise):
                    folder = Path(directory)
                    dirs[:] = [
                        name
                        for name in dirs
                        if name not in _IGNORED_DIRS
                        and not (
                            self.runtime is not None
                            and (folder / name).is_relative_to(self.runtime.session_path)
                        )
                    ]
                    for name in dirs[:]:
                        if (folder / name).is_symlink():
                            files.append(name)
                            dirs.remove(name)
                    paths.update(
                        str((folder / name).relative_to(self.root))
                        for name in files
                        if not _is_ignored_artifact_name(name)
                    )
            digest = hashlib.sha256()
            if not self._hash_paths(digest, paths, repository=repository):
                return None
            return digest.hexdigest()
        except (OSError, subprocess.SubprocessError):
            return None

    def _persist(self) -> None:
        if self.runtime is not None:
            try:
                self.runtime.set_state(
                    "verification_checks", [asdict(row) for row in self._records]
                )
            except Exception as exc:  # Keep in-memory evidence even when storage is unavailable.
                logger.warning("Could not persist verification checks (%s)", type(exc).__name__)

    def _persist_validation_issues(self) -> None:
        if self.runtime is not None:
            try:
                with self._validation_lock:
                    payload = [asdict(item) for item in self._validation_issues.values()]
                self.runtime.set_state("verification_validation_issues", payload)
            except Exception as exc:
                logger.warning(
                    "Could not persist verification validation issues (%s)", type(exc).__name__
                )

    def _normalize_issue_path(self, path: Path | str) -> str | None:
        raw = Path(path)
        if raw.is_absolute():
            try:
                resolved = raw.resolve()
            except OSError:
                resolved = raw
            if not resolved.is_relative_to(self.root):
                return None
            return str(resolved.relative_to(self.root))
        if not raw.parts or ".." in raw.parts:
            return None
        return raw.as_posix()

    def record_validation_error_sync(
        self,
        path: Path | str,
        *,
        language: str,
        message: str,
        source: str = "syntax",
    ) -> ValidationIssue | None:
        """Record an unresolved syntax/compile validation error for a source file."""
        rel = self._normalize_issue_path(path)
        if rel is None:
            return None
        first_line = next(
            (ln.strip() for ln in str(message).splitlines() if ln.strip()),
            "validation failed",
        )
        issue = ValidationIssue(
            path=rel,
            language=language.strip() or "Source",
            message=safe_error_message(first_line, limit=400),
            recorded_at=time.time(),
            revision=None,
            source=safe_error_message(source, limit=256),
        )
        with self._validation_lock:
            self._validation_issues[rel] = issue
            if len(self._validation_issues) > 128:
                oldest = min(
                    self._validation_issues.items(), key=lambda kv: kv[1].recorded_at
                )[0]
                del self._validation_issues[oldest]
        self._persist_validation_issues()
        return issue

    async def record_validation_error(
        self,
        path: Path | str,
        *,
        language: str,
        message: str,
        source: str = "syntax",
    ) -> ValidationIssue | None:
        """Async wrapper to record an unresolved syntax/compile validation error."""
        async with self._lock:
            issue = self.record_validation_error_sync(
                path, language=language, message=message, source=source
            )
            if issue is not None:
                issue.revision = await asyncio.to_thread(self._fingerprint)
                await asyncio.to_thread(self._persist_validation_issues)
            return issue

    def clear_validation_error_sync(self, path: Path | str) -> bool:
        """Clear a previously recorded validation error after a clean edit/check."""
        rel = self._normalize_issue_path(path)
        if rel is None:
            return False
        with self._validation_lock:
            removed = self._validation_issues.pop(rel, None) is not None
        if removed:
            self._persist_validation_issues()
        return removed

    async def clear_validation_error(self, path: Path | str) -> bool:
        """Async wrapper to clear a previously recorded validation error."""
        async with self._lock:
            return await asyncio.to_thread(self.clear_validation_error_sync, path)

    def _cwd_covers_issue(self, cwd: str | None, issue: ValidationIssue) -> bool:
        if cwd is None:
            return True
        try:
            cwd_path = Path(cwd).resolve()
        except OSError:
            return False
        if cwd_path == self.root:
            return True
        if (
            cwd_path.is_relative_to(self.root)
            and cwd_path.parent == self.root
            and cwd_path.name in {"build", "_build", "cmake-build-debug", "cmake-build-release"}
        ):
            return True
        issue_path = (self.root / issue.path).resolve()
        return issue_path.is_relative_to(cwd_path)

    def _clear_validation_issues_covered_by(self, record: CheckRecord) -> bool:
        if (
            record.returncode != 0
            or record.start_revision is None
            or record.end_revision != record.start_revision
        ):
            return False
        removed = False
        with self._validation_lock:
            for key in list(self._validation_issues.keys()):
                issue = self._validation_issues[key]
                if (
                    issue.recorded_at <= record.started_at
                    and self._cwd_covers_issue(record.cwd, issue)
                    and _check_covers_validation_issue(record.command, issue)
                ):
                    del self._validation_issues[key]
                    removed = True
        return removed

    async def begin(
        self,
        command: str,
        *,
        source: str = "main",
        cwd: Path | None = None,
    ) -> CheckRecord | None:
        label = check_label(command)
        if label is None:
            return None
        async with self._lock:
            record = CheckRecord(
                safe_error_message(command, limit=4000),
                label,
                safe_error_message(source, limit=256),
                time.time(),
                await asyncio.to_thread(self._fingerprint),
                cwd=str(cwd) if cwd is not None else None,
            )
            self._records.append(record)
            await asyncio.to_thread(self._persist)
            return record

    async def finish(self, record: CheckRecord | None, returncode: int | None) -> None:
        if record is None:
            return
        async with self._lock:
            if record.finished_at is not None:
                return
            record.end_revision = await asyncio.to_thread(self._fingerprint)
            record.returncode = returncode
            record.finished_at = time.time()
            cleared_issues = self._clear_validation_issues_covered_by(record)
            await asyncio.to_thread(self._persist)
            if cleared_issues:
                await asyncio.to_thread(self._persist_validation_issues)

    async def snapshot(self, *, since: float = 0) -> list[dict[str, Any]]:
        _, rows = await self.snapshot_with_revision(since=since)
        return rows

    async def snapshot_with_revision(
        self, *, since: float = 0, require_revision: bool = False
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """Evaluate all evidence against one fresh revision, skipping unneeded scans."""
        async with self._lock:
            records = [record for record in self._records if record.started_at >= since]
            with self._validation_lock:
                issues = [
                    issue
                    for issue in self._validation_issues.values()
                    if issue.recorded_at >= since
                ]
            current = (
                await asyncio.to_thread(self._fingerprint)
                if records or require_revision else None
            )
            rows: list[dict[str, Any]] = []
            for record in records:
                if record.finished_at is None:
                    state = "running"
                elif record.returncode is None:
                    state = "incomplete"
                elif None in (record.start_revision, record.end_revision, current):
                    state = "unknown"
                elif record.start_revision != record.end_revision or record.end_revision != current:
                    state = "stale"
                else:
                    state = "passed" if record.returncode == 0 else "failed"
                rows.append({**asdict(record), "state": state})
            passing_rows = [row for row in rows if row["state"] == "passed"]
            for issue in sorted(issues, key=lambda item: item.recorded_at):
                if any(
                    row["started_at"] >= issue.recorded_at
                    and self._cwd_covers_issue(row["cwd"], issue)
                    and _check_covers_validation_issue(row["command"], issue)
                    for row in passing_rows
                ):
                    continue
                rows.append(
                    {
                        "command": f"syntax/compile validation ({issue.language}): {issue.path}: {issue.message}",
                        "label": f"syntax:{issue.language.lower()}",
                        "source": issue.source,
                        "started_at": issue.recorded_at,
                        "start_revision": issue.revision,
                        "cwd": str(self.root),
                        "returncode": 1,
                        "finished_at": issue.recorded_at,
                        "end_revision": issue.revision,
                        "state": "failed",
                        "path": issue.path,
                    }
                )
            return current, rows

    async def revision(self) -> str | None:
        """Return current workspace metadata evidence, or None when unavailable."""
        async with self._lock:
            return await asyncio.to_thread(self._fingerprint)

    async def completion_blockers(
        self, since: float = 0, *, initial_revision: str | None = None
    ) -> list[dict[str, Any]]:
        """Latest observed check per command/cwd since an epoch timestamp.

        A successful rerun supersedes that command's previous failure, and a
        subsequent suite-wide pass (or a pass after a CLI/collection error)
        for the same ``(label, cwd)`` clears earlier narrow or mistyped checks.
        Missing checks create no blocker; failed, stale, incomplete, unknown,
        unresolved syntax/compile validation errors, and active checks do.
        """
        # A read-only investigation can report failures. When only validation
        # issues exist, we still need a revision to distinguish it from an edit.
        current, rows = await self.snapshot_with_revision(
            since=since, require_revision=initial_revision is not None
        )
        if initial_revision is not None and current == initial_revision:
            return []
        latest: dict[tuple[str, str | None], dict[str, Any]] = {}
        for row in rows:
            key = (row["command"], row["cwd"])
            latest[key] = row
            if row["state"] == "passed":
                scopes = _verified_label_scopes(row["command"])
                superseded = [
                    prev_key
                    for prev_key, prev_row in latest.items()
                    if prev_key != key
                    and prev_row["cwd"] == row["cwd"]
                    and (
                        (
                            all(
                                part in scopes and scopes[part]
                                for part in _split_label_parts(prev_row["label"])
                            )
                            and prev_row["state"] in {"failed", "stale", "incomplete"}
                        )
                        or (
                            prev_row["label"] in scopes
                            and prev_row["state"] in {"failed", "stale"}
                            and prev_row.get("returncode") in {2, 4, 5}
                        )
                    )
                ]
                for prev_key in superseded:
                    del latest[prev_key]
        return [row for row in latest.values() if row["state"] != "passed"]


def _raise(error: OSError) -> None:
    raise error
