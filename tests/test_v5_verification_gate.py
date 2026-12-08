"""Comprehensive v5.0.0 verification gate, polyglot check recognition, and Java/C++ validation tests."""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from nooa.context_blocks import ResultStatus, ToolCallEvent
from nooa.events import Feedback
from nooa.interactive import Done
from nooa.tools.shell_tools import ShellTools
from nooa.unifiedllm import FakeLLMClient, LLMResponse, ToolCall

from noah_code import syntax_validation
from noah_code.agent import CodingAgent
from noah_code.approvals import ApprovalBroker
from noah_code.config import DEFAULT_PERMISSION_RULES, NoahCodeConfig
from noah_code.permissions import PermissionEngine
from noah_code.runtime_state import RuntimeStateStore
from noah_code.snapshots import SnapshotJournal
from noah_code.syntax_validation import (
    _parse_and_filter_cpp_diagnostics,
    validate_source_postimage,
)
from noah_code.tools.workspace_tools import WorkspaceTools
from noah_code.verification import CheckLedger, check_label
from noah_code.workspace import Workspace


def _make_ws(tmp_path: Path) -> WorkspaceTools:
    workspace = Workspace(root=tmp_path.resolve())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, mode="build", auto_approve=True)
    approvals = ApprovalBroker(engine)
    journal = SnapshotJournal()
    journal.begin_turn()
    return WorkspaceTools(
        workspace,
        ShellTools(cwd=str(workspace.root)),
        engine,
        approvals,
        journal,
    )


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


# ---------------------------------------------------------------------------
# 1. Polyglot check_label recognition & safety
# ---------------------------------------------------------------------------


class TestPolyglotCheckLabels:
    @pytest.mark.parametrize(
        ("command", "expected"),
        [
            # Java / Gradle / Maven / javac
            ("./gradlew compileJava", "gradle compileJava"),
            ("./gradlew compileTestJava", "gradle compileTestJava"),
            ("./gradlew test", "gradle test"),
            ("./gradlew check", "gradle check"),
            ("./gradlew build", "gradle build"),
            ("./gradlew --no-daemon compileJava", "gradle compileJava"),
            ("./gradlew clean test", "gradle test"),
            ("./gradlew clean compileJava", "gradle compileJava"),
            ("./gradlew :core:compileKotlin", "gradle compileKotlin"),
            ("gradle test", "gradle test"),
            ("gradle compileJava", "gradle compileJava"),
            ("gradle --console=plain check", "gradle check"),
            ("mvn test", "mvn test"),
            ("mvn compile", "mvn compile"),
            ("mvn test-compile", "mvn test-compile"),
            ("mvn clean test", "mvn test"),
            ("mvn clean compile", "mvn compile"),
            ("mvn -f pom.xml test", "mvn test"),
            ("./mvnw -q verify", "mvn verify"),
            ("javac Main.java", "javac"),
            ("javac -d out src/main/java/Hangman.java", "javac"),
            # C / C++ / CMake / CTest / Make / Ninja
            ("cmake --build build", "cmake build"),
            ("cmake --build .", "cmake build"),
            ("cmake --build build --target all -j4", "cmake build"),
            ("cmake -B build", "cmake configure"),
            ("cmake -S . -B build && cmake --build build", "cmake configure && cmake build"),
            (
                "cmake --build build && ctest --test-dir build --output-on-failure",
                "cmake build && ctest",
            ),
            ("ctest", "ctest"),
            ("ctest --test-dir build --output-on-failure", "ctest"),
            ("make", "make build"),
            ("make -j4", "make build"),
            ("make all", "make all"),
            ("make build", "make build"),
            ("make test", "make test"),
            ("make check", "make check"),
            ("make compile", "make compile"),
            ("make -C build", "make build"),
            ("make -C build test", "make test"),
            ("make clean test", "make test"),
            ("ninja", "ninja build"),
            ("ninja -C build", "ninja build"),
            ("ninja -C build test", "ninja test"),
            ("g++ -fsyntax-only -std=c++17 main.cpp", "g++"),
            ("g++ main.cpp -o main", "g++"),
            ("g++-13 -std=c++17 foo.cpp", "g++"),
            ("clang++ -fsyntax-only -std=c++17 main.cpp", "clang++"),
            ("clang++-18 -c main.cpp", "clang++"),
            ("gcc -fsyntax-only util.c", "gcc"),
            ("clang -c util.c", "clang"),
            # Go / Rust / Python / JS / TS
            ("go test ./...", "go test"),
            ("go vet ./...", "go vet"),
            ("go build ./...", "go build"),
            ("go vet ./... && go test ./...", "go vet && go test"),
            ("cargo check", "cargo check"),
            ("cargo test", "cargo test"),
            ("cargo clippy", "cargo clippy"),
            ("cargo build", "cargo build"),
            ("pytest", "pytest"),
            ("pytest -q", "pytest"),
            ("python -m pytest", "pytest"),
            ("python3 -m pytest tests/test_a.py", "pytest"),
            ("python -m py_compile src/app.py", "py_compile"),
            ("python3 -m py_compile a.py b.py", "py_compile"),
            ("python -m compileall -q src", "compileall"),
            ("npm test", "npm test"),
            ("npm run build", "npm build"),
            ("npx jest", "jest"),
            ("npx tsc", "tsc"),
            ("npx tsc --noEmit", "tsc"),
            ("vitest", "vitest"),
            ("vitest run", "vitest"),
            ("bun test", "bun test"),
            ("node --check app.js", "node --check"),
        ],
    )
    def test_polyglot_commands_recognized(self, command: str, expected: str) -> None:
        assert check_label(command) == expected

    @pytest.mark.parametrize(
        "command",
        [
            "./gradlew clean",
            "./gradlew publish",
            "./gradlew test publish",
            "./gradlew compileJava || true",
            "mvn clean",
            "mvn deploy",
            "javac",
            "javac -help",
            "javac -version",
            "cmake",
            "cmake --help",
            "cmake -E rm -rf build",
            "cmake -P script.cmake",
            "cmake --build build; true",
            "make clean",
            "make install",
            "make -n test",
            "make SHELL=/bin/sh test",
            "make -C /tmp test",
            "make -C ../outside test",
            "ninja -n",
            "ninja -t clean",
            "g++",
            "g++ -v",
            "g++ --version",
            "g++ -E main.cpp",
            "clang++ --help",
            "python -m py_compile --help",
        ],
    )
    def test_unsafe_or_non_check_commands_rejected(self, command: str) -> None:
        assert check_label(command) is None


# ---------------------------------------------------------------------------
# 2. Java (javac) compile/syntax validation
# ---------------------------------------------------------------------------


class TestJavaCompilerValidation:
    @pytest.mark.skipif(shutil.which("javac") is None, reason="javac not installed")
    def test_catches_definite_assignment_and_syntax_errors_without_dirtying_workspace(
        self, tmp_path: Path
    ) -> None:
        src_dir = tmp_path / "src" / "main" / "java"
        src_dir.mkdir(parents=True)
        target = src_dir / "GoCounting.java"

        # Definite assignment bug (Harbor Java go-counting failure class)
        bad_final = (
            b"class GoCounting {\n"
            b"    int count(boolean flag) {\n"
            b"        final int cols;\n"
            b"        if (flag) {\n"
            b"            cols = 3;\n"
            b"        }\n"
            b"        cols = 4;\n"
            b"        return cols;\n"
            b"    }\n"
            b"}\n"
        )
        with pytest.raises(
            ValueError,
            match=r"Java syntax validation failed: .*GoCounting\.java:\d+:\d+:.*might already have been assigned",
        ):
            validate_source_postimage(target, bad_final, display="src/main/java/GoCounting.java")

        # Missing semicolon
        bad_semi = b"class GoCounting {\n    int f() {\n        int x = 1\n        return x;\n    }\n}\n"
        with pytest.raises(ValueError, match=r"Java syntax validation failed: .*';' expected"):
            validate_source_postimage(target, bad_semi, display="src/main/java/GoCounting.java")

        # Valid version passes cleanly and writes zero .class artifacts in workspace
        good = (
            b"class GoCounting {\n"
            b"    int count(boolean flag) {\n"
            b"        final int cols = flag ? 3 : 4;\n"
            b"        return cols;\n"
            b"    }\n"
            b"}\n"
        )
        validate_source_postimage(target, good, display="src/main/java/GoCounting.java")
        assert not list(tmp_path.rglob("*.class"))

    @pytest.mark.skipif(shutil.which("javac") is None, reason="javac not installed")
    def test_resolves_sibling_classes_and_catches_wrong_constructor_arity_and_missing_symbol(
        self, tmp_path: Path
    ) -> None:
        src_dir = tmp_path / "src" / "main" / "java"
        src_dir.mkdir(parents=True)
        (src_dir / "Output.java").write_text(
            "class Output {\n"
            "    final String secret;\n"
            "    final int remaining;\n"
            "    Output(String secret, int remaining) {\n"
            "        this.secret = secret;\n"
            "        this.remaining = remaining;\n"
            "    }\n"
            "}\n"
        )
        hangman = src_dir / "Hangman.java"

        # Wrong constructor arity (Harbor Java hangman failure class)
        bad_ctor = (
            b"class Hangman {\n"
            b"    Output start() {\n"
            b'        return new Output("secret");\n'
            b"    }\n"
            b"}\n"
        )
        with pytest.raises(
            ValueError,
            match=r"Java syntax validation failed: .*Hangman\.java:3:\d+:.*constructor Output in class Output cannot be applied",
        ):
            validate_source_postimage(hangman, bad_ctor, display="src/main/java/Hangman.java")

        # Local cannot find symbol (Harbor Java satellite failure class)
        bad_sym = (
            b"class Hangman {\n"
            b"    Output start() {\n"
            b"        return new Output(missingSecret, 5);\n"
            b"    }\n"
            b"}\n"
        )
        with pytest.raises(
            ValueError,
            match=r"Java syntax validation failed: .*Hangman\.java:3:\d+:.*cannot find symbol.*missingSecret",
        ):
            validate_source_postimage(hangman, bad_sym, display="src/main/java/Hangman.java")

        # Valid call to sibling class succeeds
        good = (
            b"class Hangman {\n"
            b"    Output start() {\n"
            b'        return new Output("secret", 6);\n'
            b"    }\n"
            b"}\n"
        )
        validate_source_postimage(hangman, good, display="src/main/java/Hangman.java")

    @pytest.mark.skipif(shutil.which("javac") is None, reason="javac not installed")
    def test_handles_missing_external_gradle_deps_without_false_positives_but_catches_local_bugs(
        self, tmp_path: Path
    ) -> None:
        src_dir = tmp_path / "src" / "main" / "java"
        src_dir.mkdir(parents=True)
        rest_api = src_dir / "RestApi.java"

        # Valid code referencing third-party org.json (not on classpath) MUST pass cleanly
        valid_with_ext_dep = (
            b"import org.json.JSONArray;\n"
            b"import org.json.JSONObject;\n"
            b"class RestApi {\n"
            b"    String get(String url, JSONObject payload) {\n"
            b"        JSONArray users = new JSONArray();\n"
            b"        return users.toString();\n"
            b"    }\n"
            b"}\n"
        )
        validate_source_postimage(rest_api, valid_with_ext_dep, display="src/main/java/RestApi.java")

        # Same file WITH a local definite-assignment bug MUST STILL BE CAUGHT!
        broken_with_ext_dep = (
            b"import org.json.JSONArray;\n"
            b"import org.json.JSONObject;\n"
            b"class RestApi {\n"
            b"    String get(boolean flag, JSONObject payload) {\n"
            b"        final int cols;\n"
            b"        if (flag) { cols = 1; }\n"
            b"        cols = 2;\n"
            b"        JSONArray users = new JSONArray();\n"
            b"        return users.toString() + cols;\n"
            b"    }\n"
            b"}\n"
        )
        with pytest.raises(
            ValueError,
            match=r"Java syntax validation failed: .*RestApi\.java:7:\d+:.*might already have been assigned",
        ):
            validate_source_postimage(
                rest_api, broken_with_ext_dep, display="src/main/java/RestApi.java"
            )

        # Typo in JDK java.util import MUST STILL BE CAUGHT (not ignored as external dep)
        bad_jdk_import = (
            b"import java.util.ArryList;\n"
            b"class RestApi {}\n"
        )
        with pytest.raises(ValueError, match=r"Java syntax validation failed:"):
            validate_source_postimage(rest_api, bad_jdk_import, display="src/main/java/RestApi.java")

    def test_java_graceful_fallback_when_javac_missing_or_times_out(self, tmp_path: Path) -> None:
        target = tmp_path / "Main.java"
        with patch.object(syntax_validation.shutil, "which", return_value=None):
            # Valid braces pass when javac is missing
            validate_source_postimage(target, b"class Main { int x = unknownVar; }\n", display="Main.java")
            # Tier 3 still catches unclosed braces
            with pytest.raises(ValueError, match=r"Java syntax validation failed:"):
                validate_source_postimage(target, b"class Main {\n", display="Main.java")

        with (
            patch.object(syntax_validation.shutil, "which", return_value="/usr/bin/javac"),
            patch.object(
                syntax_validation.subprocess,
                "run",
                side_effect=subprocess.TimeoutExpired(["javac"], 8.0),
            ),
        ):
            validate_source_postimage(target, b"class Main { int x = unknownVar; }\n", display="Main.java")


# ---------------------------------------------------------------------------
# 3. C++ (g++ / clang++) compile/syntax validation
# ---------------------------------------------------------------------------


class TestCppCompilerValidation:
    @pytest.mark.skipif(
        shutil.which("g++") is None and shutil.which("clang++") is None,
        reason="g++/clang++ not installed",
    )
    def test_catches_cpp_syntax_type_and_sibling_header_errors(self, tmp_path: Path) -> None:
        (tmp_path / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\nproject(bob)\nset(CMAKE_CXX_STANDARD 17)\n"
        )
        hdr = tmp_path / "bob.h"
        hdr.write_text(
            "#pragma once\n"
            "#include <string>\n"
            "namespace bob {\n"
            "std::string hey(const std::string& input);\n"
            "}\n"
        )
        cpp = tmp_path / "bob.cpp"

        # Missing semicolon
        bad_semi = (
            b'#include "bob.h"\n'
            b"namespace bob {\n"
            b"std::string hey(const std::string& input) {\n"
            b"    int n = 1\n"
            b"    return input;\n"
            b"}\n"
            b"}\n"
        )
        with pytest.raises(ValueError, match=r"C\+\+ syntax validation failed: .*bob\.cpp:"):
            validate_source_postimage(cpp, bad_semi, display="bob.cpp")

        # Undeclared identifier
        bad_ident = (
            b'#include "bob.h"\n'
            b"namespace bob {\n"
            b"std::string hey(const std::string& input) {\n"
            b"    return missing_symbol;\n"
            b"}\n"
            b"}\n"
        )
        with pytest.raises(ValueError, match=r"C\+\+ syntax validation failed: .*bob\.cpp:4:\d+:"):
            validate_source_postimage(cpp, bad_ident, display="bob.cpp")

        # Invalid C++ .h header (missing semicolon in struct)
        bad_hdr = (
            b"#pragma once\n"
            b"#include <string>\n"
            b"namespace bob {\n"
            b"struct Config { int retries }\n"
            b"}\n"
        )
        with pytest.raises(ValueError, match=r"C\+\+ syntax validation failed: .*bob\.h:"):
            validate_source_postimage(hdr, bad_hdr, display="bob.h")

        # Valid C++ implementation passes cleanly
        good_cpp = (
            b'#include "bob.h"\n'
            b"namespace bob {\n"
            b"std::string hey(const std::string& input) {\n"
            b'    return input.empty() ? "Fine." : "Whatever.";\n'
            b"}\n"
            b"}\n"
        )
        validate_source_postimage(cpp, good_cpp, display="bob.cpp")

    @pytest.mark.skipif(
        shutil.which("g++") is None and shutil.which("clang++") is None,
        reason="g++/clang++ not installed",
    )
    def test_cpp_missing_third_party_include_fails_open_without_false_positive(
        self, tmp_path: Path
    ) -> None:
        cpp = tmp_path / "client.cpp"
        content = (
            b'#include "third_party/nonexistent_sdk.hpp"\n'
            b"int main() { return 0; }\n"
        )
        validate_source_postimage(cpp, content, display="client.cpp")

    def test_cpp_diagnostic_parser_handles_both_gcc_and_clang_missing_include_and_hash_error(
        self,
    ) -> None:
        # GCC missing header
        gcc_missing = "<stdin>:1:10: fatal error: boost/asio.hpp: No such file or directory\ncompilation terminated.\n"
        assert _parse_and_filter_cpp_diagnostics(gcc_missing, '#include <boost/asio.hpp>\n') is None

        # Clang missing header
        clang_missing = "<stdin>:1:10: fatal error: 'catch2/catch.hpp' file not found\n1 error generated.\n"
        assert _parse_and_filter_cpp_diagnostics(clang_missing, '#include "catch2/catch.hpp"\n') is None

        # #error guard skipped for both GCC and Clang
        assert _parse_and_filter_cpp_diagnostics(
            "<stdin>:1:2: error: #error Don't include directly\n",
            "#error Don't include directly\n",
        ) == []
        assert _parse_and_filter_cpp_diagnostics(
            "<stdin>:1:2: error: Don't include directly\n",
            "#error Don't include directly\n",
        ) == []

        # Genuine GCC error retained
        gcc_err = (
            "<stdin>: In function 'int main()':\n"
            "<stdin>:2:12: error: expected ';' before 'return'\n"
        )
        parsed = _parse_and_filter_cpp_diagnostics(gcc_err, "int main() {\n  int x = 1\n  return x;\n}\n")
        assert parsed is not None and len(parsed) == 1
        assert (parsed[0].line, parsed[0].col) == (2, 12)

    def test_cpp_graceful_fallback_when_compiler_missing_or_times_out(self, tmp_path: Path) -> None:
        target = tmp_path / "main.cpp"
        with patch.object(syntax_validation.shutil, "which", return_value=None):
            validate_source_postimage(target, b"int main() { return unknown_var; }\n", display="main.cpp")
            with pytest.raises(ValueError, match=r"C\+\+ syntax validation failed:"):
                validate_source_postimage(target, b"int main() {\n", display="main.cpp")

        with (
            patch.object(syntax_validation.shutil, "which", return_value="/usr/bin/g++"),
            patch.object(
                syntax_validation.subprocess,
                "run",
                side_effect=subprocess.TimeoutExpired(["g++"], 5.0),
            ),
        ):
            validate_source_postimage(target, b"int main() { return unknown_var; }\n", display="main.cpp")


# ---------------------------------------------------------------------------
# 4. CheckLedger completion_blockers, superseding, validation issues & staleness
# ---------------------------------------------------------------------------


class TestCheckLedgerVerificationGate:
    @pytest.mark.asyncio
    async def test_polyglot_compile_failure_blocks_and_suite_pass_supersedes(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "Main.java").write_text("class Main {}\n")
        ledger = CheckLedger(tmp_path)

        # Failed ./gradlew compileJava blocks completion
        compile_fail = await ledger.begin("./gradlew compileJava", cwd=tmp_path)
        assert compile_fail is not None
        await ledger.finish(compile_fail, 1)
        blockers = await ledger.completion_blockers()
        assert [(b["label"], b["state"]) for b in blockers] == [("gradle compileJava", "failed")]

        # Narrow test does NOT supersede compileJava failure
        narrow = await ledger.begin("./gradlew test --tests SingleTest", cwd=tmp_path)
        await ledger.finish(narrow, 0)
        assert len(await ledger.completion_blockers()) == 1

        # Suite-wide ./gradlew test supersedes earlier compileJava failure
        suite_pass = await ledger.begin("./gradlew test", cwd=tmp_path)
        await ledger.finish(suite_pass, 0)
        assert await ledger.completion_blockers() == []

    @pytest.mark.asyncio
    async def test_cmake_and_gpp_failures_block_and_cmake_build_clears(self, tmp_path: Path) -> None:
        (tmp_path / "main.cpp").write_text("int main() { return 0; }\n")
        ledger = CheckLedger(tmp_path)

        gpp_fail = await ledger.begin("g++ -fsyntax-only -std=c++17 main.cpp", cwd=tmp_path)
        assert gpp_fail is not None
        await ledger.finish(gpp_fail, 1)

        cmake_chain_fail = await ledger.begin(
            "cmake -B build && cmake --build build", cwd=tmp_path
        )
        assert cmake_chain_fail is not None
        await ledger.finish(cmake_chain_fail, 2)
        assert len(await ledger.completion_blockers()) == 2

        # Passing suite-wide cmake --build build clears both g++ and compound cmake configure && build
        cmake_pass = await ledger.begin("cmake --build build", cwd=tmp_path)
        await ledger.finish(cmake_pass, 0)
        assert await ledger.completion_blockers() == []

    @pytest.mark.asyncio
    async def test_unresolved_syntax_validation_error_blocks_until_clean_edit_or_passing_check(
        self, tmp_path: Path
    ) -> None:
        ws = _make_ws(tmp_path)
        try:
            # 1. Invalid Python edit fails pre-write validation AND records blocker on CheckLedger
            with pytest.raises(ValueError, match="Python syntax validation failed"):
                await ws.write("app.py", "def broken(:\n    pass\n")

            blockers = await ws._verification.completion_blockers()
            assert len(blockers) == 1
            assert blockers[0]["state"] == "failed"
            assert "app.py" in blockers[0]["command"]
            assert blockers[0]["label"] == "syntax:python"

            # Respects `since` boundary
            future_since = time.time() + 1.0
            assert await ws._verification.completion_blockers(since=future_since) == []

            # Unrelated language check (go test) does NOT clear Python validation blocker
            go_ok = await ws._verification.begin("go test ./...", cwd=tmp_path)
            await ws._verification.finish(go_ok, 0)
            blockers_after_go = await ws._verification.completion_blockers()
            assert len(blockers_after_go) == 1
            assert blockers_after_go[0]["label"] == "syntax:python"

            # Clean edit clears the syntax:python blocker immediately (and marks earlier go test stale)
            await ws.write("app.py", "def fixed():\n    return 1\n")
            after_clean = await ws._verification.completion_blockers()
            assert [row["label"] for row in after_clean] == ["go test"]
            assert after_clean[0]["state"] == "stale"

            # Re-running go test clears its stale state too
            go_rerun = await ws._verification.begin("go test ./...", cwd=tmp_path)
            await ws._verification.finish(go_rerun, 0)
            assert await ws._verification.completion_blockers() == []

            # Clean edit alone (with no prior checks since boundary) clears a new syntax error to []
            boundary = time.time()
            with pytest.raises(ValueError, match="Python syntax validation failed"):
                await ws.write("app.py", "def broken2(:\n    pass\n")
            assert len(await ws._verification.completion_blockers(since=boundary)) == 1
            await ws.write("app.py", "def fixed2():\n    return 2\n")
            assert await ws._verification.completion_blockers(since=boundary) == []

            # 2. Validation blocker also clears when a matching passing build/compile check runs
            java_since = time.time()
            await ws._verification.record_validation_error(
                "src/main/java/Hangman.java",
                language="Java",
                message="variable cols might already have been assigned",
            )
            java_blockers = await ws._verification.completion_blockers(since=java_since)
            assert len(java_blockers) == 1
            assert java_blockers[0]["label"] == "syntax:java"

            # Subdirectory check must NOT clear root Java error
            sub_dir = tmp_path / "other"
            sub_dir.mkdir()
            sub_pass = await ws._verification.begin("./gradlew compileJava", cwd=sub_dir)
            await ws._verification.finish(sub_pass, 0)
            assert len(await ws._verification.completion_blockers(since=java_since)) == 1

            # Root passing ./gradlew compileJava clears it!
            gradle_pass = await ws._verification.begin("./gradlew compileJava", cwd=tmp_path)
            await ws._verification.finish(gradle_pass, 0)
            assert await ws._verification.completion_blockers(since=java_since) == []
        finally:
            await ws.close()

    @pytest.mark.asyncio
    async def test_validation_issues_persist_across_ledger_reopen(self, tmp_path: Path) -> None:
        runtime = RuntimeStateStore(tmp_path / "session")
        first = CheckLedger(tmp_path, runtime)
        await first.record_validation_error(
            "foo.cpp", language="C++", message="expected ';' before 'return'"
        )
        reopened = CheckLedger(tmp_path, RuntimeStateStore(tmp_path / "session"))
        blockers = await reopened.completion_blockers()
        assert len(blockers) == 1
        assert blockers[0]["state"] == "failed"
        assert "foo.cpp" in blockers[0]["command"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("git", [False, True])
    @pytest.mark.parametrize(
        ("rel_path", "check_cmd", "initial", "updated"),
        [
            ("src/main/java/App.java", "./gradlew test", "class App {}\n", "class App { int x = 1; }\n"),
            ("src/app.cpp", "cmake --build build && ctest --test-dir build", "int main() { return 0; }\n", "int main() { return 1; }\n"),
            ("main.go", "go test ./...", "package main\n", "package main\nvar x = 1\n"),
            ("src/lib.rs", "cargo test", "pub fn a() -> i32 { 1 }\n", "pub fn a() -> i32 { 2 }\n"),
            ("app.py", "pytest -q", "x = 1\n", "x = 2\n"),
            ("index.ts", "npx tsc --noEmit", "export const x = 1;\n", "export const x = 2;\n"),
        ],
    )
    async def test_final_edit_marks_prior_passing_polyglot_check_stale_in_git_and_non_git(
        self,
        tmp_path: Path,
        git: bool,
        rel_path: str,
        check_cmd: str,
        initial: str,
        updated: str,
    ) -> None:
        target = tmp_path / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(initial)
        if git:
            _git(tmp_path, "init", "-q")
            _git(tmp_path, "add", rel_path)

        ledger = CheckLedger(tmp_path)
        rec = await ledger.begin(check_cmd, cwd=tmp_path)
        assert rec is not None
        await ledger.finish(rec, 0)
        assert await ledger.completion_blockers() == []

        # Final edit after passing check must mark the check stale and block completion!
        target.write_text(updated)
        blockers = await ledger.completion_blockers()
        assert len(blockers) == 1
        assert blockers[0]["state"] == "stale"
        assert blockers[0]["command"] == check_cmd

        # Re-running the check against the final edit clears the blocker cleanly
        rec2 = await ledger.begin(check_cmd, cwd=tmp_path)
        await ledger.finish(rec2, 0)
        assert await ledger.completion_blockers() == []

    @pytest.mark.asyncio
    async def test_non_git_compiler_outputs_do_not_self_stale_passing_checks(
        self, tmp_path: Path
    ) -> None:
        """Compiled outputs (.class, .o, CMakeFiles, Testing) must not make passing checks stale."""
        (tmp_path / "Main.java").write_text("class Main {}\n")
        (tmp_path / "main.cpp").write_text("int main() { return 0; }\n")
        ledger = CheckLedger(tmp_path)

        jrec = await ledger.begin("javac Main.java", cwd=tmp_path)
        (tmp_path / "Main.class").write_bytes(b"\xca\xfe\xba\xbe")
        await ledger.finish(jrec, 0)

        crec = await ledger.begin("cmake --build . && ctest", cwd=tmp_path)
        (tmp_path / "CMakeFiles").mkdir()
        (tmp_path / "CMakeFiles" / "build.mark").write_text("ok")
        (tmp_path / "Testing" / "Temporary").mkdir(parents=True)
        (tmp_path / "Testing" / "Temporary" / "LastTest.log").write_text("passed")
        (tmp_path / "CMakeCache.txt").write_text("cache")
        (tmp_path / "main.o").write_bytes(b"\x7fELF")
        await ledger.finish(crec, 0)

        assert await ledger.completion_blockers() == []

    @pytest.mark.asyncio
    async def test_agent_completion_gate_defers_on_failed_cmake_build_until_fixed(
        self, tmp_path: Path
    ) -> None:
        """End-to-end CodingAgent deferral when cmake --build fails, then recovery."""
        # Create a fake `cmake` executable in a local bin dir on PATH or directly invoked
        cmake_script = tmp_path / "cmake"
        cmake_script.write_text(
            f"#!{sys.executable}\n"
            "from pathlib import Path\n"
            "raise SystemExit(0 if 'return 42;' in Path('app.cpp').read_text() else 1)\n"
        )
        cmake_script.chmod(0o700)
        (tmp_path / "app.cpp").write_text("int main() { return 0; }\n")

        cmd = f"{shlex.quote(str(cmake_script))} --build build"

        def _tool(name: str, arguments: dict, key: str) -> LLMResponse:
            return LLMResponse(
                raw_response=None,
                content="",
                tool_calls=[ToolCall(id=key, name=name, arguments=json.dumps(arguments))],
                finish_reason="tool_calls",
                usage=None,
            )

        responses = [
            # Step 1: edit app.cpp (still wrong for fake cmake) and run cmake --build build -> exit 1
            _tool(
                "execute_python",
                {
                    "code": (
                        "await self.ws.write('app.cpp', 'int main() { return 1; }\\n')\n"
                        f"print(await self.ws.run({cmd!r}))"
                    )
                },
                "step1",
            ),
            # Step 2: attempt premature completion -> must be deferred!
            _tool("return_result", {"result": {"explanation": "All done"}}, "premature"),
            # Step 3: fix app.cpp and re-run cmake --build build -> exit 0
            _tool(
                "execute_python",
                {
                    "code": (
                        "await self.ws.write('app.cpp', 'int main() { return 42; }\\n')\n"
                        f"print(await self.ws.run({cmd!r}))"
                    )
                },
                "step3",
            ),
            # Step 4: now complete cleanly
            _tool("return_result", {"result": {"explanation": "Fixed and verified"}}, "final"),
        ]

        config = NoahCodeConfig.model_validate(
            {
                "auto_approve": True,
                "unsafe_inprocess_code_execution": True,
                "session_dir": str(tmp_path / "sessions"),
                "summarization": {"policy": "none"},
            }
        )
        agent = CodingAgent(
            Workspace(root=tmp_path.resolve()), config, llm=FakeLLMClient(responses)
        )
        try:
            result = await agent.handle({"user_messages": ["Fix the C++ build and verify."]})
            events = list(agent.event_manager.values())
        finally:
            await agent.close_tools()

        assert isinstance(result, Done)
        assert "return 42;" in (tmp_path / "app.cpp").read_text()
        returns = [
            ev for ev in events if isinstance(ev, ToolCallEvent) and ev.name == "return_result"
        ]
        assert len(returns) == 2
        assert returns[0].result.result_status == ResultStatus.ERROR
        assert "Completion deferred" in returns[0].result.content
        assert returns[1].result.result_status == ResultStatus.COMPLETE
        assert any(
            isinstance(ev, Feedback) and "Completion deferred" in ev.content for ev in events
        )

    @pytest.mark.asyncio
    async def test_agent_completion_gate_defers_on_unresolved_syntax_validation_error(
        self, tmp_path: Path
    ) -> None:
        """If an edited file hits a syntax/compile error and is not fixed, Done is deferred."""
        (tmp_path / "helper.py").write_text("VALUE = 1\n")
        (tmp_path / "app.py").write_text("VALUE = 1\n")

        def _tool(name: str, arguments: dict, key: str) -> LLMResponse:
            return LLMResponse(
                raw_response=None,
                content="",
                tool_calls=[ToolCall(id=key, name=name, arguments=json.dumps(arguments))],
                finish_reason="tool_calls",
                usage=None,
            )

        responses = [
            # Step 1: edit helper.py cleanly, then attempt broken edit on app.py (caught & recorded)
            _tool(
                "execute_python",
                {
                    "code": (
                        "await self.ws.write('helper.py', 'VALUE = 2\\n')\n"
                        "try:\n"
                        "    await self.ws.write('app.py', 'def broken(:\\n    pass\\n')\n"
                        "except ValueError as e:\n"
                        "    print(e)\n"
                    )
                },
                "step1",
            ),
            # Step 2: attempt premature Done without fixing app.py -> deferred!
            _tool("return_result", {"result": {"explanation": "Done anyway"}}, "premature"),
            # Step 3: fix app.py cleanly -> clears validation blocker
            _tool(
                "execute_python",
                {"code": "await self.ws.write('app.py', 'def fixed():\\n    return 2\\n')"},
                "step3",
            ),
            # Step 4: now Done succeeds
            _tool("return_result", {"result": {"explanation": "Fixed cleanly"}}, "final"),
        ]

        config = NoahCodeConfig.model_validate(
            {
                "auto_approve": True,
                "unsafe_inprocess_code_execution": True,
                "session_dir": str(tmp_path / "sessions"),
                "summarization": {"policy": "none"},
            }
        )
        agent = CodingAgent(
            Workspace(root=tmp_path.resolve()), config, llm=FakeLLMClient(responses)
        )
        try:
            result = await agent.handle({"user_messages": ["Update helper.py and app.py."]})
            events = list(agent.event_manager.values())
        finally:
            await agent.close_tools()

        assert isinstance(result, Done)
        assert "def fixed" in (tmp_path / "app.py").read_text()
        returns = [
            ev for ev in events if isinstance(ev, ToolCallEvent) and ev.name == "return_result"
        ]
        assert len(returns) == 2
        assert returns[0].result.result_status == ResultStatus.ERROR
        assert "Completion deferred" in returns[0].result.content
        assert "app.py" in returns[0].result.content
        assert returns[1].result.result_status == ResultStatus.COMPLETE

    @pytest.mark.skipif(shutil.which("javac") is None, reason="javac not installed")
    def test_java_before_fail_open_on_preexisting_error_but_catches_new_error(
        self, tmp_path: Path
    ) -> None:
        target = tmp_path / "Legacy.java"
        preexisting = b"class Legacy {\n    int f() { return unknownOld; }\n}\n"
        # Same pre-existing error -> fail-open so legacy broken files stay editable
        still_same = b"class Legacy {\n    // comment\n    int f() { return unknownOld; }\n}\n"
        validate_source_postimage(target, still_same, display="Legacy.java", before=preexisting)
        # Introducing a NEW error -> caught!
        with_new_bug = b"class Legacy {\n    int f() { return unknownOld; }\n    int g() { int x = 1\n return x; }\n}\n"
        with pytest.raises(ValueError, match=r"Java syntax validation failed:"):
            validate_source_postimage(target, with_new_bug, display="Legacy.java", before=preexisting)

    @pytest.mark.skipif(
        shutil.which("g++") is None and shutil.which("clang++") is None,
        reason="g++/clang++ not installed",
    )
    def test_cpp_before_fail_open_on_preexisting_error_but_catches_new_error(
        self, tmp_path: Path
    ) -> None:
        target = tmp_path / "legacy.cpp"
        preexisting = b"int f() { return unknown_old; }\n"
        still_same = b"// comment\nint f() { return unknown_old; }\n"
        validate_source_postimage(target, still_same, display="legacy.cpp", before=preexisting)
        with_new_bug = b"int f() { return unknown_old; }\nint g() { int x = 1\n return x; }\n"
        with pytest.raises(ValueError, match=r"C\+\+ syntax validation failed:"):
            validate_source_postimage(target, with_new_bug, display="legacy.cpp", before=preexisting)
