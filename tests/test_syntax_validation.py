"""Comprehensive tests for 3-tier zero-false-positive pre-write syntax validation."""

from __future__ import annotations

import re
import shutil
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from nooa.tools.shell_tools import ShellTools

from noah_code import syntax_validation
from noah_code.approvals import ApprovalBroker
from noah_code.config import DEFAULT_PERMISSION_RULES
from noah_code.permissions import PermissionEngine
from noah_code.snapshots import SnapshotJournal
from noah_code.syntax_validation import validate_source_postimage
from noah_code.tools.workspace_tools import WorkspaceTools
from noah_code.workspace import Workspace


def _validate(rel: str, content: str | bytes, *, before: str | bytes | None = None) -> None:
    data = content.encode("utf-8") if isinstance(content, str) else content
    prev = before.encode("utf-8") if isinstance(before, str) else before
    validate_source_postimage(Path(rel), data, display=rel, before=prev)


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


# ---------------------------------------------------------------------------
# Tier 1 — Exact in-process grammar parsers
# ---------------------------------------------------------------------------


class TestTier1JsonAndJsonc:
    def test_strict_json_valid_and_invalid(self) -> None:
        _validate("data.json", '{"a": [1, 2, true, null]}\n')
        with pytest.raises(ValueError, match=r"JSON syntax validation failed: data\.json:1:\d+:.*No files changed"):
            _validate("data.json", '{"a": 1,}\n')
        with pytest.raises(ValueError, match=r"JSON syntax validation failed: data\.json: invalid UTF-8"):
            _validate("data.json", b"\xff\xfe")

    @pytest.mark.parametrize(
        "path",
        [
            "config.jsonc",
            "tsconfig.json",
            "tsconfig.app.json",
            "jsconfig.json",
            ".vscode/settings.json",
            ".devcontainer/devcontainer.json",
        ],
    )
    def test_jsonc_valid_comments_trailing_commas_and_urls(self, path: str) -> None:
        content = (
            "// Leading comment\n"
            "{\n"
            '  "url": "https://example.com/a//b/*c*/",\n'
            '  "escaped": "quote \\" // still string",\n'
            '  "backslash": "dir\\\\", // real comment after escaped backslash\n'
            "  /* multi-line\n"
            "     block comment */\n"
            '  "items": [\n'
            "    1,\n"
            "    2, // trailing comma before comment\n"
            "  ],\n"
            '  "enabled": true,\n'
            "}\n"
        )
        _validate(path, content)

    def test_jsonc_invalid_preserves_exact_line_and_column(self) -> None:
        content = (
            "// line 1 comment\n"
            "/* line 2\n"
            "   line 3 */\n"
            "{\n"
            '  "a": 1,\n'
            '  "b": \n'
            "}\n"
        )
        with pytest.raises(ValueError, match=r"JSONC syntax validation failed: tsconfig\.json:7:1:") as exc:
            _validate("tsconfig.json", content)
        assert "No files changed." in str(exc.value)
        assert "^" in str(exc.value)

    def test_jsonc_unterminated_block_comment_caught(self) -> None:
        content = '{\n  /* unterminated\n  "a": 1\n}\n'
        with pytest.raises(
            ValueError,
            match=r"JSONC syntax validation failed: config\.jsonc:2:3: unterminated block comment",
        ):
            _validate("config.jsonc", content)

    @pytest.mark.parametrize("bad", ["[,]", "{,}", "[1, ,]", '{"a": ,}'])
    def test_jsonc_rejects_stray_and_double_commas(self, bad: str) -> None:
        with pytest.raises(ValueError, match="JSONC syntax validation failed"):
            _validate("tsconfig.json", bad)

    def test_existing_commented_json_validated_as_jsonc(self) -> None:
        before = '// custom config\n{"a": 1,}\n'
        _validate("custom.json", '// custom config\n{"a": 2,}\n', before=before)
        with pytest.raises(ValueError, match=r"JSONC syntax validation failed: custom\.json:"):
            _validate("custom.json", '// custom config\n{"a": \n', before=before)


class TestTier1Toml:
    def test_toml_valid_and_invalid(self) -> None:
        _validate("pyproject.toml", '[project]\nname = "demo"\n')
        with pytest.raises(ValueError, match=r"TOML syntax validation failed: pyproject\.toml:\d+:\d+:"):
            _validate("pyproject.toml", "[project\nname = 1\n")


class TestTier1Yaml:
    def test_yaml_valid_multidoc_anchors_cfn_mkdocs_and_gha(self) -> None:
        _validate("multi.yaml", "---\na: 1\n---\nb: 2\n...\n")
        _validate("anchors.yml", "base: &b\n  x: 1\nchild:\n  <<: *b\n  y: 2\n")
        _validate(
            "template.yaml",
            (
                "AWSTemplateFormatVersion: '2010-09-09'\n"
                "Resources:\n"
                "  Bucket:\n"
                "    Type: AWS::S3::Bucket\n"
                "    Properties:\n"
                '      BucketName: !Sub "${AWS::StackName}-assets"\n'
                "      Other: !Ref OtherResource\n"
                "      Arn: !GetAtt [Role, Arn]\n"
            ),
        )
        _validate(
            "mkdocs.yml",
            (
                "markdown_extensions:\n"
                "  - pymdownx.superfences:\n"
                "      custom_fences:\n"
                "        - name: mermaid\n"
                "          format: !!python/name:pymdownx.superfences.fence_code_format\n"
            ),
        )
        _validate(
            ".github/workflows/ci.yml",
            (
                "name: CI\n"
                "on: push\n"
                "jobs:\n"
                "  test:\n"
                "    runs-on: ubuntu-latest\n"
                "    steps:\n"
                '      - run: echo "${{ github.sha }}"\n'
                "        env:\n"
                "          TOK: ${{ secrets.TOK }}\n"
            ),
        )
        _validate("empty.yaml", "# comment only\n")

    @pytest.mark.parametrize(
        "path,content",
        [
            ("deploy.yaml", "apiVersion: v1\nmetadata:\n  name: {{ .Values.name }}\n"),
            ("deploy.yml", "{% if prod %}\nreplicas: 3\n{% endif %}\n"),
            ("svc.yaml", "data:\n  {{- range $k, $v := .Values.data }}\n  {{ $k }}: {{ $v }}\n  {{- end }}\n"),
            ("charts/app/templates/deployment.yaml", 'metadata:\n  name: "{{ .Release.Name }}"\n  bad: [\n'),
            ("templates/config.yml", 'x: "{{ .Values.x }}"\n  bad: [\n'),
        ],
    )
    def test_yaml_skips_helm_and_jinja_templates(self, path: str, content: str) -> None:
        _validate(path, content)

    @pytest.mark.parametrize(
        "content",
        [
            "a:\n  b: 1\n c: 2\n",
            "a:\n\tb: 1\n",
            'a: "unterminated\n',
            "a: [1, 2\n",
            "a: *undefined_alias\n",
            "env:\n  TOK: ${{ secrets.TOK }}\nbad: [1, 2\n",
        ],
    )
    def test_yaml_invalid_rejected_with_location(self, content: str) -> None:
        with pytest.raises(ValueError, match=r"YAML syntax validation failed: cfg\.yaml:\d+:\d+:.*No files changed"):
            _validate("cfg.yaml", content)


class TestTier1Xml:
    @pytest.mark.parametrize(
        "path,content",
        [
            ("pom.xml", "<project><modelVersion>4.0.0</modelVersion></project>\n"),
            ("icon.svg", '<svg xmlns="http://www.w3.org/2000/svg"><circle cx="5" cy="5" r="4"/></svg>\n'),
            ("App.csproj", '<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><TargetFramework>net8.0</TargetFramework></PropertyGroup></Project>\n'),
            ("Lib.fsproj", "<Project><ItemGroup/></Project>\n"),
            ("Old.vbproj", "<Project><ItemGroup/></Project>\n"),
            ("Directory.Build.props", "<Project><PropertyGroup/></Project>\n"),
            ("Custom.targets", "<Project><Target Name=\"Build\"/></Project>\n"),
            (
                "Info.plist",
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
                "<plist version=\"1.0\"><dict><key>Name</key><string>App</string></dict></plist>\n",
            ),
            ("page.xhtml", '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>Hi</p></body></html>\n'),
        ],
    )
    def test_xml_family_valid(self, path: str, content: str) -> None:
        _validate(path, content)

    def test_xml_skips_binary_bplist_entities_templates_and_large_files(self) -> None:
        _validate("Info.plist", b"bplist00\xd1\x01\x02\x00\x08")
        _validate("data.xml", b"<root>\x00broken")
        _validate("dtd.xml", '<!DOCTYPE a [<!ENTITY x "1">]><a/>')
        _validate("tmpl.xml", "<root>{{ value }}</root>")
        _validate("tmpl.svg", "<svg>{% if x %}<g>{% endif %}</svg>")
        _validate("tmpl.xhtml", "<html><%= title %></html>")
        _validate(
            "doc.xhtml",
            '<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Strict//EN" "http://www.w3.org/TR/xhtml1/DTD/xhtml1-strict.dtd">'
            "<html><body>&nbsp;</body></html>",
        )
        # >2MB skips cleanly
        _validate("huge.xml", b"<root>" + (b"a" * (2 * 1024 * 1024 + 10)))

    @pytest.mark.parametrize("path", ["bad.xml", "bad.svg", "App.csproj", "Info.plist"])
    def test_xml_invalid_rejected_with_position(self, path: str) -> None:
        with pytest.raises(ValueError, match=r"XML syntax validation failed: .*:\d+:\d+:.*No files changed"):
            _validate(path, "<root>\n  <child>\n</root>\n")


# ---------------------------------------------------------------------------
# Tier 2 — Pure-parse stdin subprocess validators
# ---------------------------------------------------------------------------


class TestTier2SubprocessValidators:
    def test_shell_bashisms_and_shebang_dispatch(self, tmp_path: Path) -> None:
        sentinel = tmp_path / "EXECUTED"
        # .sh without shebang defaults to bash -n (allows bashisms, executes nothing)
        _validate(
            "deploy.sh",
            f'if [[ -n "ok" ]]; then\n  arr=(1 2 3)\n  touch "{sentinel}"\n  echo "${{arr[0]}}"\nfi\n',
        )
        assert not sentinel.exists()

        with pytest.raises(ValueError, match=r"Shell syntax validation failed: deploy\.sh:\d+:\d+:"):
            _validate("deploy.sh", "if true; then\n  echo hi\n")

        # Explicit bash / zsh / sh shebangs
        _validate("run.bash", "#!/usr/bin/env bash\n[[ -z '' ]] && echo ok\n")
        with pytest.raises(ValueError, match=r"Shell syntax validation failed: run\.bash:"):
            _validate("run.bash", "#!/usr/bin/env bash\nif true; then\n")

        if shutil.which("zsh"):
            _validate("init.zsh", "#!/usr/bin/env zsh\nfor x in a b; do echo $x; done\n")
            with pytest.raises(ValueError, match=r"Shell syntax validation failed: init\.zsh:"):
                _validate("init.zsh", "#!/usr/bin/env zsh\nif true; then\n  echo hi\n")

        _validate("posix.sh", "#!/bin/sh\nif true; then\n  echo ok\nfi\n")
        with pytest.raises(ValueError, match=r"Shell syntax validation failed: posix\.sh:"):
            _validate("posix.sh", "#!/bin/sh\nif true; then\n")

        # Non-POSIX shebang skips cleanly
        _validate("fish_script.sh", "#!/usr/bin/env fish\nfunction foo; end; if test 1 -eq 1\n")
        _validate("py_script.sh", "#!/usr/bin/env python3\ndef f(): return 1\n")

    def test_shell_uses_scrubbed_env_and_stdin(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-must-be-scrubbed")
        captured_env: dict[str, str] = {}

        def fake_run(cmd, *, input, capture_output, timeout, env, check):
            captured_env.update(env)
            assert input == b"echo ok\n"
            assert timeout == syntax_validation._SUBPROCESS_TIMEOUT_SECONDS
            return subprocess.CompletedProcess(cmd, 0, b"", b"")

        with patch.object(syntax_validation.subprocess, "run", side_effect=fake_run):
            _validate("clean.sh", "echo ok\n")
        assert "OPENAI_API_KEY" not in captured_env

    def test_go_gofmt_and_fallback_when_absent(self) -> None:
        if shutil.which("gofmt"):
            _validate("main.go", 'package main\nfunc main() { println("ok") }\n')
            with pytest.raises(ValueError, match=r"Go syntax validation failed: main\.go:\d+:\d+:"):
                _validate("main.go", "package main\nfunc main() {\n\tfmt.Println(\n}\n")
            # Fail-open if before also fails gofmt
            broken_before = "package main\nfunc broken( {\n"
            _validate("main.go", "package main\nfunc still_broken( {\n", before=broken_before)

        # Fallback to Tier 3 Go lexer when gofmt is absent
        with patch.object(syntax_validation.shutil, "which", return_value=None):
            _validate(
                "main.go",
                'package main\nvar s = `raw ( { \\ "`\nvar r = \'(\'\nfunc main() {}\n',
            )
            with pytest.raises(ValueError, match=r"Go syntax validation failed: main\.go:"):
                _validate("main.go", "package main\nfunc main() {\n")
            with pytest.raises(ValueError, match=r"Go syntax validation failed: main\.go:"):
                _validate("main.go", "package main\nvar s = `unclosed\n")

    def test_ruby_validator_and_before_fail_open(self, tmp_path: Path) -> None:
        if shutil.which("ruby"):
            sentinel = tmp_path / "RUBY_EXECUTED"
            _validate("app.rb", f'File.write("{sentinel}", "x")\ndef hi\n  puts 1\nend\n')
            assert not sentinel.exists()
            with pytest.raises(ValueError, match=r"Ruby syntax validation failed: app\.rb:\d+:\d+:"):
                _validate("app.rb", "def hi\n  puts 1\n")
            # Fail-open if before also failed
            _validate("app.rb", "def hi\n  puts 2\n", before="def hi\n  puts 1\n")

    def test_php_validator_mocked_and_fail_open(self) -> None:
        with (
            patch.object(syntax_validation.shutil, "which", return_value="/usr/bin/php"),
            patch.object(
                syntax_validation.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(
                    ["/usr/bin/php", "-n", "-l"],
                    0,
                    b"No syntax errors detected in Standard input code\n",
                    b"",
                ),
            ),
        ):
            _validate("index.php", "<?php echo 'ok';\n")

        err_out = b"Parse error: syntax error, unexpected '}' in Standard input code on line 3\n"
        with (
            patch.object(syntax_validation.shutil, "which", return_value="/usr/bin/php"),
            patch.object(
                syntax_validation.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(["/usr/bin/php", "-n", "-l"], 255, err_out, b""),
            ),
        ):
            with pytest.raises(
                ValueError,
                match=r"PHP syntax validation failed: index\.php:3:1: syntax error, unexpected '}'",
            ):
                _validate("index.php", "<?php\necho 1;\n}\n")

            # Fail-open when before also fails
            _validate("index.php", "<?php\necho 1;\n}\n", before="<?php\n}\n")

    def test_tier2_fail_open_on_missing_binary_timeout_and_oversized(self) -> None:
        with patch.object(syntax_validation.shutil, "which", return_value=None):
            _validate("broken.rb", "def unclosed\n")
            _validate("broken.php", "<?php {{{")
            _validate("broken.sh", "if true; then\n")

        with (
            patch.object(syntax_validation.shutil, "which", return_value="/bin/bash"),
            patch.object(
                syntax_validation.subprocess,
                "run",
                side_effect=subprocess.TimeoutExpired(["bash", "-n"], 0.5),
            ),
        ):
            _validate("slow.sh", "if true; then\n")

        # >512KB skips Tier 2 without running subprocess
        with patch.object(syntax_validation.subprocess, "run") as mock_run:
            _validate("huge.sh", b"if true; then\n" + (b"#" * (512 * 1024 + 10)))
            mock_run.assert_not_called()

    def test_js_never_invokes_node_check_subprocess(self) -> None:
        with patch.object(syntax_validation.subprocess, "run") as mock_run:
            _validate("esm.js", "export default function greet(x) { return `hi ${x}`; }\n")
            mock_run.assert_not_called()


# ---------------------------------------------------------------------------
# Tier 3 — Zero-false-positive torture suite & real corruption detection
# ---------------------------------------------------------------------------


class TestTier3TortureSuite:
    @pytest.mark.parametrize(
        "path,content",
        [
            # .tsx / .jsx skipped completely (JSX prose, apostrophes, parens, generics)
            ("App.tsx", "export const App = <T extends A>() => <p>Don't stop (1)</p>;\n"),
            ("Card.jsx", "export function Card() { return <div>It's fine (unclosed</div>; }\n"),
            # .js with JSX heuristic skipped
            ("Legacy.js", "export function Legacy() { return <p>Don't stop (1)</p>; }\n"),
            ("Frag.js", "export const Frag = () => <>Don't (1)</>;\n"),
            # .ts / .mts / .cts / .mjs / .cjs valid torture cases
            ("nested.ts", "const s = `a ${`b ${c}`}`;\nconst t = `x ${fn({k: `v ${1}`})}`;\n"),
            (
                "regex.ts",
                "const r1 = /[({'\"]/g;\n"
                "const r2 = /foo\\/bar[/]baz/gi;\n"
                "function f(s: string) { if (s) return /'(\"/.test(s); }\n"
                "const div = (a + b) / c / d;\n"
                "const nonNullDiv = (a! / b) + c / d;\n"
                "const callNonNullDiv = (foo()! / bar[0]!) + baz!! / 2;\n"
                "const prefixNotRegex = !/[(]/.test(s) && a != /[(]/.source && a !== /[(]/.source;\n"
                "const propDiv = mod.default / 2 + arr[0] / 3;\n"
                "const items = xs.map(x => /[/]/.test(x));\n",
            ),
            ("generics.ts", "const m: Map<string, Array<Record<string, T>>> = new Map();\nconst ok = a < b && c > d;\n"),
            ("cli.mjs", "#!/usr/bin/env node\nexport const x = [1, 2];\n"),
            ("mod.mts", "export type Pair<A, B> = [A, B];\n"),
            ("mod.cts", "const re = /[({'\"]/u;\nmodule.exports = re;\n"),
            ("mod.cjs", "const x = 'a' + \"b\";\nmodule.exports = { x };\n"),
            # Rust valid torture cases
            (
                "lib.rs",
                "#![allow(unused)]\n"
                "fn borrow<'a, 'b: 'a>(x: &'a str) -> &'b str { x }\n"
                "fn lifetimes(_: &'static str, _: &'_ str) {\n"
                "    'outer: loop { break 'outer; }\n"
                "    let chars = ('(', '\"', '\\'', '\\x7f', '\\u{7B}', b'{', '🦀');\n"
                '    let raw0 = r"({\'";\n'
                '    let raw1 = r#"({\'""#;\n'
                '    let raw2 = r##"a "# ("##;\n'
                '    let braw = br#"("#;\n'
                '    let craw = cr#"("#;\n'
                "    let r#type = 1;\n"
                "    let r#match = r#type;\n"
                "    /* outer /* inner ( { */ still comment */\n"
                "}\n",
            ),
            # C / C++ valid torture cases
            (
                "main.cpp",
                "#include <iostream>\n"
                "int main() {\n"
                "    int big = 1'000'000 + 0xDEAD'BEEF + 0b1010'0101;\n"
                "    auto ch = u8'(';\n"
                '    const char* s = R"raw(({)raw";\n'
                '    const char* s2 = u8R"(({)";\n'
                "    // line splice \\\n"
                "    still a comment (\n"
                "    return big;\n"
                "}\n",
            ),
            (
                "split.cpp",
                "void work();\n"
                "void run(bool fast, bool slow) {\n"
                "#ifdef USE_FAST\n"
                "if (fast) {\n"
                "#else\n"
                "if (slow) {\n"
                "#endif\n"
                "    work();\n"
                "}\n"
                "}\n",
            ),
            ("warn.h", "#error Don't include directly\nint ok(void);\n"),
            # Java valid torture cases
            (
                "Main.java",
                'class Main {\n  String s = """\n    ({[\n    \\"escaped\\"\n    """;\n  char c = \'(\';\n}\n',
            ),
            # Kotlin valid torture cases
            (
                "App.kt",
                '/* outer /* inner ( */ still */\n'
                'fun `doesn\'t break (1)`() {\n'
                '    val raw = """({ ${mapOf("a" to 1)} """\n'
                '    val s = "hi ${listOf(1, 2)}"\n'
                "    val c = '('\n"
                "}\n",
            ),
            ("build.kts", "#!/usr/bin/env kotlin\nprintln(\"ok ${1 + 2}\")\n"),
            # Swift valid torture cases
            (
                "App.swift",
                '/* outer /* inner ( */ still */\n'
                'let raw = #"a\\({)"#\n'
                'let rawInterp = #"a\\#(foo(1))"#\n'
                'let raw2 = ##"a\\#({)"##\n'
                'let s = "a\\(foo(1))"\n'
                'let multi = """\n  \\(bar([1]))\n  """\n'
                "let re = #/a(b/#\n"
                "let multiRe = #/\n"
                "    (?<name>\\w+) \\(\n"
                "/#\n"
                "let multiRe2 = ##/\n"
                "    foo /# (\n"
                "/##\n"
                "let bareRe = /foo\\(bar/\n"
                "let bareClass = /[({'\"]/ \n"
                "let divSpaced = (a / b) + c / d\n"
                "let divTight = (a/b) + c/d\n"
                "let divBang = (a!/b) + c/d\n"
                "let matched = s.contains(/foo\\(bar/)\n"
                "let condRe = ok ? /a(/ : /b)/\n",
            ),
            (
                "Cond.swift",
                "#if DEBUG\nif a {\n#else\nif b {\n#endif\n  run()\n}\n",
            ),
            # C# valid torture cases
            (
                "Program.cs",
                '#region Don\'t touch\n'
                'class P {\n'
                '    string v = @"a""b(";\n'
                '    string emptyV = @"";\n'
                '    string i1 = $"x={{y}}";\n'
                '    string i2 = $"x={foo(1)}";\n'
                '    string i3 = $"x={a?.Name:(0)}";\n'
                '    string i4 = $"x={{{y}}}";\n'
                '    string iv = $@"a""{{b}}({c})";\n'
                '    string raw = """\n      ({[\n      """;\n'
                '    string raw2 = $$"""{{foo("a")}} {literal}""";\n'
                "}\n"
                "#endregion\n",
            ),
            (
                "Cond.cs",
                "#if DEBUG\nif (a) {\n#else\nif (b) {\n#endif\n  Run();\n}\n",
            ),
            # Zig valid torture cases
            (
                "main.zig",
                "const std = @import(\"std\");\n"
                "const msg =\n"
                "    \\\\multiline ( { \" '\n"
                "    \\\\line 2\n"
                ";\n"
                'const @"foo(bar)" = \'(\';\n'
                "pub fn main() void {}\n",
            ),
            # CSS / SCSS / LESS valid torture cases
            (
                "styles.scss",
                "// scss line comment (\n"
                ".hero {\n"
                "  background: url(https://x.com/a/b?c=1);\n"
                '  background-image: url("https://x.com/img.png");\n'
                '  content: "#{"nested"}";\n'
                "  /* block ( */\n"
                "}\n",
            ),
            (
                "styles.less",
                "// less comment (\n.btn { background: url(https://x.com/a); }\n",
            ),
            (
                "styles.css",
                ".btn { background: url(https://x.com/a); content: 'a ( b'; }\n",
            ),
        ],
    )
    def test_valid_torture_fixtures_never_false_positive(self, path: str, content: str) -> None:
        _validate(path, content)

    @pytest.mark.parametrize(
        "path,content,lang",
        [
            # Dropped closing brace
            ("app.ts", "function f() {\n  return 1;\n", "TypeScript"),
            ("plain.js", 'const html = "<div>hi</div>";\nfunction f() {\n  return html;\n', "JavaScript"),
            ("lib.rs", "fn main() {\n    let x = 1;\n", "Rust"),
            ("main.cpp", "int main() {\n    return 0;\n", "C++"),
            ("util.c", "int add(int a, int b) {\n    return a + b;\n", "C"),
            ("header.hpp", "struct S {\n    int x;\n", "C++"),
            ("Main.java", "class Main {\n    void f() {}\n", "Java"),
            ("App.kt", "fun main() {\n    println(1)\n", "Kotlin"),
            ("App.swift", "func main() {\n    print(1)\n", "Swift"),
            ("Program.cs", "class P {\n    void M() {}\n", "C#"),
            ("main.zig", "pub fn main() void {\n", "Zig"),
            ("styles.scss", ".btn {\n  color: red;\n", "SCSS"),
            # Mismatched delimiter
            ("app.ts", "const a = [1, 2};\n", "TypeScript"),
            ("lib.rs", "fn main() { let a = [1, 2); }\n", "Rust"),
            ("main.zig", "const a = .{ 1, 2 ];\n", "Zig"),
            # Unclosed block comment (including nested & #ifdef files!)
            ("app.ts", "/* unclosed comment\nconst x = 1;\n", "TypeScript"),
            ("lib.rs", "/* outer /* inner */ still unclosed\n", "Rust"),
            ("App.kt", "/* outer /* inner */ still unclosed\n", "Kotlin"),
            ("App.swift", "#if DEBUG\n/* outer /* inner */\n#endif\n", "Swift"),
            ("split.cpp", "#ifdef X\n/* unclosed\n#endif\n", "C++"),
            ("cond.cs", "#if DEBUG\n/* unclosed\n#endif\n", "C#"),
            ("styles.css", "/* unclosed comment\n.a {}\n", "CSS"),
            # Unclosed string / raw string / template literal
            ("app.ts", 'const s = "unclosed\n', "TypeScript"),
            ("div_broken.ts", "const x = (a! / b + c / d;\n", "TypeScript"),
            ("tmpl.ts", "const s = `unclosed ${1}`\nconst t = `oops\n", "TypeScript"),
            ("lib.rs", 'let s = r#"unclosed\n', "Rust"),
            ("main.cpp", 'const char* s = R"raw(unclosed\n', "C++"),
            ("Main.java", 'class M { String s = """unclosed; }\n', "Java"),
            ("App.swift", 'let s = #"unclosed\n', "Swift"),
            ("DivBroken.swift", "let x = (a/b + c/d\n", "Swift"),
            ("Program.cs", 'class P { string s = @"unclosed; }\n', "C#"),
            ("main.zig", 'const s = "unclosed\n', "Zig"),
            ("styles.scss", ".a { background: url(https://x.com/unclosed; }\n", "SCSS"),
            # Plain .css does NOT treat // as a comment
            ("styles.css", "// (\n.a {}\n", "CSS"),
        ],
    )
    def test_real_corruptions_are_rejected(self, path: str, content: str, lang: str) -> None:
        with pytest.raises(
            ValueError,
            match=rf"{re.escape(lang)} syntax validation failed: .*:\d+:\d+:.*No files changed",
        ):
            _validate(path, content)

    def test_tier3_safety_valves_before_invalid_and_oversized(self) -> None:
        # Existing file already fails lexical check -> fail open
        _validate("legacy.ts", "function a() {\n  const x = 2;\n", before="function a() {\n  const x = 1;\n")
        # >512KB skips cleanly
        _validate("bundle.ts", b"function a() {\n" + (b" " * (512 * 1024 + 10)))
        # Binary file skips cleanly
        _validate("bin.rs", b"fn broken( {\x00")

    def test_tier1_and_tier3_latency_under_50ms(self) -> None:
        ts_sample = ("export function f(x: number): Map<string, number> { return new Map(); }\n" * 200).encode()
        yaml_sample = ("service:\n  replicas: 3\n  env:\n    - name: A\n      value: '1'\n" * 200).encode()
        t0 = time.perf_counter()
        validate_source_postimage(Path("big.ts"), ts_sample, display="big.ts")
        validate_source_postimage(Path("big.yaml"), yaml_sample, display="big.yaml")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 50.0


# ---------------------------------------------------------------------------
# End-to-end WorkspaceTools pre-write rejection (zero disk mutation)
# ---------------------------------------------------------------------------


class TestWorkspaceToolsIntegration:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "path,good,bad,expected_prefix",
        [
            ("config.yaml", "service:\n  port: 8080\n", "service:\n  port: [8080\n", "YAML syntax validation failed"),
            ("tsconfig.json", '// ts\n{"compilerOptions": {"strict": true,}}\n', '// ts\n{"compilerOptions": {\n', "JSONC syntax validation failed"),
            ("icon.svg", "<svg><g/></svg>\n", "<svg><g></svg>\n", "XML syntax validation failed"),
            ("deploy.sh", "if [[ -n ok ]]; then\n  echo hi\nfi\n", "if [[ -n ok ]]; then\n  echo hi\n", "Shell syntax validation failed"),
            ("app.ts", "export const f = () => `ok ${1}`;\n", "export const f = () => {\n  return 1;\n", "TypeScript syntax validation failed"),
            ("lib.rs", "fn main() { let _ = r#\"(\"#; }\n", "fn main() { let _ = [1, 2); }\n", "Rust syntax validation failed"),
            ("styles.scss", ".a { background: url(https://x.com); }\n", ".a { color: red;\n", "SCSS syntax validation failed"),
        ],
    )
    async def test_write_edit_and_apply_patch_reject_without_disk_mutation(
        self, tmp_path: Path, path: str, good: str, bad: str, expected_prefix: str
    ) -> None:
        ws = _make_ws(tmp_path)
        try:
            # 1. Invalid create via write() leaves no file on disk
            with pytest.raises(ValueError, match=expected_prefix):
                await ws.write(path, bad)
            target = tmp_path / path
            assert not target.exists()
            assert not ws._journal._current.mutations

            # 2. Valid create succeeds
            await ws.write(path, good)
            assert target.read_text() == good
            orig_stat = target.stat()

            # 3. Invalid edit() preserves original bytes & mtime
            with pytest.raises(ValueError, match=expected_prefix):
                await ws.edit(path, good, bad)
            assert target.read_text() == good
            assert target.stat().st_mtime_ns == orig_stat.st_mtime_ns

            # 4. Invalid multi-file apply_patch() aborts entire batch atomically
            sibling = tmp_path / "sibling.txt"
            sibling.write_text("unchanged\n")
            with pytest.raises(ValueError, match=expected_prefix):
                await ws.apply_patch(
                    [
                        {"path": "sibling.txt", "old": "unchanged\n", "new": "mutated\n"},
                        {"path": path, "old": good, "new": bad},
                    ]
                )
            assert sibling.read_text() == "unchanged\n"
            assert target.read_text() == good
            assert not list(tmp_path.rglob("*.noah-*"))
        finally:
            await ws.close()

    @pytest.mark.asyncio
    async def test_existing_invalid_tier3_file_fails_open_on_edit(self, tmp_path: Path) -> None:
        ws = _make_ws(tmp_path)
        try:
            target = tmp_path / "legacy.ts"
            target.write_text("function legacy() {\n  const x = 1;\n")
            await ws.edit("legacy.ts", "const x = 1;", "const x = 2;")
            assert target.read_text() == "function legacy() {\n  const x = 2;\n"
        finally:
            await ws.close()
