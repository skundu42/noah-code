"""Stdlib-only multi-language LSP catalog, monorepo root detection, and binary discovery.

Kept strictly free of heavy dependencies (no ``nooa``, ``litellm``, ``textual``,
``httpx``, or ``pydantic``) so both ``noah_code.doctor`` and
``noah_code.tools.lsp_tools`` can import it with near-zero startup cost.
"""

from __future__ import annotations

import os
import shutil
import sys
import tomllib
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

BinarySource = Literal["override", "project", "PATH", "toolchain"]


@dataclass(frozen=True)
class ServerCandidate:
    """One language-server executable candidate and its default LSP settings."""

    command: tuple[str, ...]
    initialization_options: Mapping[str, Any] = field(default_factory=dict)
    workspace_settings: Mapping[str, Any] = field(default_factory=dict)
    inject_typescript_tsdk: bool = False
    install_hint: str = ""


@dataclass(frozen=True)
class ResolvedServer:
    """Concrete language-server invocation resolved for ``(language, project_root)``."""

    language: str
    command: tuple[str, ...]
    project_root: Path
    source: BinarySource
    initialization_options: dict[str, Any] = field(default_factory=dict)
    workspace_settings: dict[str, Any] = field(default_factory=dict)
    install_hint: str = ""


@dataclass(frozen=True)
class _LanguageSpec:
    candidates: tuple[ServerCandidate, ...]
    root_markers: tuple[str, ...] = ()
    workspace_markers: tuple[str, ...] = ()
    local_bin_dirs: tuple[tuple[str, ...], ...] = ()
    install_hint: str = ""
    family: str = ""


# Canonical LSP languageId mapping by lowercased file suffix.
LANGUAGE_EXTENSIONS: dict[str, str] = {
    # TypeScript / JavaScript / React
    ".ts": "typescript",
    ".tsx": "typescriptreact",
    ".mts": "typescript",
    ".cts": "typescript",
    ".js": "javascript",
    ".jsx": "javascriptreact",
    ".mjs": "javascript",
    ".cjs": "javascript",
    # Web frameworks
    ".vue": "vue",
    ".svelte": "svelte",
    ".astro": "astro",
    # Python
    ".py": "python",
    ".pyi": "python",
    # Systems & compiled
    ".go": "go",
    ".rs": "rust",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hh": "cpp",
    ".hpp": "cpp",
    ".hxx": "cpp",
    ".m": "objective-c",
    ".mm": "objective-cpp",
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".swift": "swift",
    ".cs": "csharp",
    ".zig": "zig",
    ".zon": "zig",
    # Dynamic & functional
    ".rb": "ruby",
    ".rake": "ruby",
    ".gemspec": "ruby",
    ".php": "php",
    ".ex": "elixir",
    ".exs": "elixir",
    ".heex": "elixir",
    ".lua": "lua",
    ".ml": "ocaml",
    ".mli": "ocaml",
    ".gleam": "gleam",
    ".nix": "nix",
    ".hs": "haskell",
    ".lhs": "haskell",
    ".dart": "dart",
    ".scala": "scala",
    ".sc": "scala",
    # Shell, DevOps, Schema, Web & Data
    ".sh": "shellscript",
    ".bash": "shellscript",
    ".zsh": "shellscript",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".jsonc": "jsonc",
    ".dockerfile": "dockerfile",
    ".containerfile": "dockerfile",
    ".tf": "terraform",
    ".tfvars": "terraform",
    ".hcl": "terraform",
    ".prisma": "prisma",
    ".css": "css",
    ".scss": "scss",
    ".less": "less",
    ".html": "html",
    ".htm": "html",
    ".toml": "toml",
}

_LANGUAGE_ALIASES: dict[str, str] = {
    "py": "python",
    "python3": "python",
    "ts": "typescript",
    "tsx": "typescriptreact",
    "js": "javascript",
    "jsx": "javascriptreact",
    "rs": "rust",
    "golang": "go",
    "c++": "cpp",
    "cxx": "cpp",
    "objc": "objective-c",
    "obj-c": "objective-c",
    "objcpp": "objective-cpp",
    "obj-cpp": "objective-cpp",
    "kt": "kotlin",
    "cs": "csharp",
    "c#": "csharp",
    "rb": "ruby",
    "ex": "elixir",
    "bash": "shellscript",
    "sh": "shellscript",
    "zsh": "shellscript",
    "shell": "shellscript",
    "yml": "yaml",
    "docker": "dockerfile",
    "containerfile": "dockerfile",
    "tf": "terraform",
    "hcl": "terraform",
    "ml": "ocaml",
    "hs": "haskell",
}

# Fallback override keys so e.g. overriding ``typescript`` also covers ``typescriptreact``.
_OVERRIDE_FALLBACKS: dict[str, tuple[str, ...]] = {
    "typescriptreact": ("typescript",),
    "javascriptreact": ("javascript",),
    "objective-c": ("c",),
    "objective-cpp": ("cpp", "c"),
    "jsonc": ("json",),
    "scss": ("css",),
    "less": ("css",),
}

_NODE_BIN_DIRS: tuple[tuple[str, ...], ...] = (("node_modules", ".bin"),)
_PYTHON_BIN_DIRS: tuple[tuple[str, ...], ...] = (
    ((".venv", "Scripts"), ("venv", "Scripts"), (".venv", "bin"), ("venv", "bin"))
    if os.name == "nt"
    else ((".venv", "bin"), ("venv", "bin"))
)
_PHP_BIN_DIRS: tuple[tuple[str, ...], ...] = (
    ("node_modules", ".bin"),
    ("vendor", "bin"),
)

_DENO_CANDIDATE = ServerCandidate(
    command=("deno", "lsp"),
    initialization_options={"enable": True, "lint": True},
    workspace_settings={"deno": {"enable": True, "lint": True}},
    install_hint="curl -fsSL https://deno.land/install.sh | sh",
)

_JS_TS_CANDIDATES: tuple[ServerCandidate, ...] = (
    ServerCandidate(
        command=("vtsls", "--stdio"),
        workspace_settings={
            "typescript": {"suggest": {"autoImports": True}},
            "javascript": {"suggest": {"autoImports": True}},
        },
        install_hint="npm install -g @vtsls/language-server typescript",
    ),
    ServerCandidate(
        command=("typescript-language-server", "--stdio"),
        install_hint="npm install -g typescript-language-server typescript",
    ),
)

_JS_TS_SPEC = _LanguageSpec(
    candidates=_JS_TS_CANDIDATES,
    root_markers=("deno.json", "deno.jsonc", "tsconfig.json", "jsconfig.json", "package.json"),
    local_bin_dirs=_NODE_BIN_DIRS,
    install_hint="npm install -g @vtsls/language-server typescript",
    family="typescript/javascript",
)

_C_FAMILY_SPEC = _LanguageSpec(
    candidates=(
        ServerCandidate(
            command=("clangd",),
            install_hint="brew install llvm  # or: apt install clangd",
        ),
    ),
    root_markers=(
        "compile_commands.json",
        "compile_flags.txt",
        ".clangd",
        "CMakeLists.txt",
        "meson.build",
        "Makefile",
    ),
    install_hint="brew install llvm  # or: apt install clangd",
    family="c/c++",
)

_CSS_SPEC = _LanguageSpec(
    candidates=(
        ServerCandidate(
            command=("vscode-css-language-server", "--stdio"),
            workspace_settings={"css": {"validate": True}, "scss": {"validate": True}, "less": {"validate": True}},
            install_hint="npm install -g vscode-langservers-extracted",
        ),
    ),
    root_markers=("package.json",),
    local_bin_dirs=_NODE_BIN_DIRS,
    install_hint="npm install -g vscode-langservers-extracted",
    family="css",
)

_JSON_SPEC = _LanguageSpec(
    candidates=(
        ServerCandidate(
            command=("vscode-json-language-server", "--stdio"),
            workspace_settings={"json": {"validate": {"enable": True}}},
            install_hint="npm install -g vscode-langservers-extracted",
        ),
    ),
    root_markers=("package.json",),
    local_bin_dirs=_NODE_BIN_DIRS,
    install_hint="npm install -g vscode-langservers-extracted",
    family="json",
)

_CATALOG: dict[str, _LanguageSpec] = {
    "typescript": _JS_TS_SPEC,
    "typescriptreact": _JS_TS_SPEC,
    "javascript": _JS_TS_SPEC,
    "javascriptreact": _JS_TS_SPEC,
    "vue": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("vue-language-server", "--stdio"),
                inject_typescript_tsdk=True,
                install_hint="npm install -g @vue/language-server typescript",
            ),
        ),
        root_markers=(
            "nuxt.config.ts",
            "nuxt.config.js",
            "vite.config.ts",
            "vite.config.js",
            "tsconfig.json",
            "jsconfig.json",
            "package.json",
        ),
        local_bin_dirs=_NODE_BIN_DIRS,
        install_hint="npm install -g @vue/language-server typescript",
        family="vue",
    ),
    "svelte": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("svelteserver", "--stdio"),
                inject_typescript_tsdk=True,
                install_hint="npm install -g svelte-language-server",
            ),
        ),
        root_markers=(
            "svelte.config.js",
            "svelte.config.ts",
            "svelte.config.mjs",
            "tsconfig.json",
            "jsconfig.json",
            "package.json",
        ),
        local_bin_dirs=_NODE_BIN_DIRS,
        install_hint="npm install -g svelte-language-server",
        family="svelte",
    ),
    "astro": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("astro-ls", "--stdio"),
                inject_typescript_tsdk=True,
                install_hint="npm install -g @astrojs/language-server typescript",
            ),
        ),
        root_markers=(
            "astro.config.mjs",
            "astro.config.ts",
            "astro.config.js",
            "tsconfig.json",
            "package.json",
        ),
        local_bin_dirs=_NODE_BIN_DIRS,
        install_hint="npm install -g @astrojs/language-server typescript",
        family="astro",
    ),
    "python": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("ty", "server"),
                install_hint="uv tool install ty",
            ),
            ServerCandidate(
                command=("basedpyright-langserver", "--stdio"),
                install_hint="uv tool install basedpyright",
            ),
            ServerCandidate(
                command=("pyright-langserver", "--stdio"),
                install_hint="npm install -g pyright",
            ),
            ServerCandidate(
                command=("pyrefly", "lsp"),
                install_hint="uv tool install pyrefly",
            ),
            ServerCandidate(
                command=("pylsp",),
                install_hint="uv tool install python-lsp-server",
            ),
        ),
        root_markers=(
            "pyproject.toml",
            "ty.toml",
            "pyrightconfig.json",
            "setup.py",
            "setup.cfg",
            "Pipfile",
            "requirements.txt",
        ),
        local_bin_dirs=_PYTHON_BIN_DIRS,
        install_hint="uv tool install ty  # or: uv tool install basedpyright",
        family="python",
    ),
    "go": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("gopls",),
                install_hint="go install golang.org/x/tools/gopls@latest",
            ),
        ),
        workspace_markers=("go.work",),
        root_markers=("go.mod",),
        install_hint="go install golang.org/x/tools/gopls@latest",
        family="go",
    ),
    "rust": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("rust-analyzer",),
                install_hint="rustup component add rust-analyzer",
            ),
        ),
        root_markers=("Cargo.toml",),
        install_hint="rustup component add rust-analyzer",
        family="rust",
    ),
    "c": _C_FAMILY_SPEC,
    "cpp": _C_FAMILY_SPEC,
    "objective-c": _C_FAMILY_SPEC,
    "objective-cpp": _C_FAMILY_SPEC,
    "java": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("jdtls",),
                install_hint="brew install jdtls",
            ),
        ),
        workspace_markers=("settings.gradle.kts", "settings.gradle"),
        root_markers=("pom.xml", "build.gradle.kts", "build.gradle", "mvnw", "gradlew"),
        install_hint="brew install jdtls",
        family="java",
    ),
    "kotlin": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("kotlin-lsp", "--stdio"),
                install_hint="brew install kotlin-language-server",
            ),
            ServerCandidate(
                command=("kotlin-language-server",),
                install_hint="brew install kotlin-language-server",
            ),
        ),
        workspace_markers=("settings.gradle.kts", "settings.gradle"),
        root_markers=("build.gradle.kts", "build.gradle", "pom.xml"),
        install_hint="brew install kotlin-language-server",
        family="kotlin",
    ),
    "swift": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("sourcekit-lsp",),
                install_hint="xcode-select --install  # or install Swift toolchain",
            ),
        ),
        root_markers=("Package.swift",),
        install_hint="xcode-select --install  # or install Swift toolchain",
        family="swift",
    ),
    "csharp": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("csharp-ls",),
                install_hint="dotnet tool install --global csharp-ls",
            ),
            ServerCandidate(
                command=("omnisharp", "--languageserver"),
                install_hint="brew install omnisharp/omnisharp-roslyn/omnisharp-mono",
            ),
        ),
        workspace_markers=("*.sln", "*.slnx"),
        root_markers=("*.csproj",),
        install_hint="dotnet tool install --global csharp-ls",
        family="csharp",
    ),
    "zig": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("zls",),
                install_hint="brew install zls",
            ),
        ),
        root_markers=("build.zig.zon", "build.zig"),
        install_hint="brew install zls",
        family="zig",
    ),
    "ruby": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("ruby-lsp",),
                install_hint="gem install ruby-lsp",
            ),
            ServerCandidate(
                command=("solargraph", "stdio"),
                install_hint="gem install solargraph",
            ),
        ),
        root_markers=("Gemfile", ".ruby-version", "Rakefile"),
        install_hint="gem install ruby-lsp",
        family="ruby",
    ),
    "php": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("intelephense", "--stdio"),
                install_hint="npm install -g intelephense",
            ),
            ServerCandidate(
                command=("phpactor", "language-server"),
                install_hint="composer global require phpactor/phpactor",
            ),
        ),
        root_markers=("composer.json",),
        local_bin_dirs=_PHP_BIN_DIRS,
        install_hint="npm install -g intelephense",
        family="php",
    ),
    "elixir": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("expert", "--stdio"),
                install_hint="brew install elixir-ls  # or install expert",
            ),
            ServerCandidate(
                command=("elixir-ls",),
                install_hint="brew install elixir-ls",
            ),
            ServerCandidate(
                command=("language_server.sh",),
                install_hint="brew install elixir-ls",
            ),
        ),
        root_markers=("mix.exs",),
        install_hint="brew install elixir-ls",
        family="elixir",
    ),
    "lua": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("lua-language-server",),
                install_hint="brew install lua-language-server",
            ),
        ),
        root_markers=(".luarc.json", ".luarc.jsonc", ".luacheckrc", "stylua.toml"),
        install_hint="brew install lua-language-server",
        family="lua",
    ),
    "shellscript": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("bash-language-server", "start"),
                install_hint="npm install -g bash-language-server",
            ),
        ),
        local_bin_dirs=_NODE_BIN_DIRS,
        install_hint="npm install -g bash-language-server",
        family="bash",
    ),
    "yaml": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("yaml-language-server", "--stdio"),
                workspace_settings={"yaml": {"validate": True}},
                install_hint="npm install -g yaml-language-server",
            ),
        ),
        local_bin_dirs=_NODE_BIN_DIRS,
        install_hint="npm install -g yaml-language-server",
        family="yaml",
    ),
    "json": _JSON_SPEC,
    "jsonc": _JSON_SPEC,
    "dockerfile": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("docker-langserver", "--stdio"),
                install_hint="npm install -g dockerfile-language-server-nodejs",
            ),
        ),
        local_bin_dirs=_NODE_BIN_DIRS,
        install_hint="npm install -g dockerfile-language-server-nodejs",
        family="dockerfile",
    ),
    "terraform": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("terraform-ls", "serve"),
                install_hint="brew install hashicorp/tap/terraform-ls",
            ),
        ),
        root_markers=(".terraform.lock.hcl", "main.tf", "terraform.tf"),
        install_hint="brew install hashicorp/tap/terraform-ls",
        family="terraform",
    ),
    "prisma": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("prisma-language-server", "--stdio"),
                install_hint="npm install -g @prisma/language-server",
            ),
        ),
        root_markers=("schema.prisma", "package.json"),
        local_bin_dirs=_NODE_BIN_DIRS,
        install_hint="npm install -g @prisma/language-server",
        family="prisma",
    ),
    "css": _CSS_SPEC,
    "scss": _CSS_SPEC,
    "less": _CSS_SPEC,
    "html": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("vscode-html-language-server", "--stdio"),
                install_hint="npm install -g vscode-langservers-extracted",
            ),
        ),
        root_markers=("package.json",),
        local_bin_dirs=_NODE_BIN_DIRS,
        install_hint="npm install -g vscode-langservers-extracted",
        family="html",
    ),
    "ocaml": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("ocamllsp",),
                install_hint="opam install ocaml-lsp-server",
            ),
        ),
        workspace_markers=("dune-workspace",),
        root_markers=("dune-project", "*.opam"),
        install_hint="opam install ocaml-lsp-server",
        family="ocaml",
    ),
    "gleam": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("gleam", "lsp"),
                install_hint="brew install gleam",
            ),
        ),
        root_markers=("gleam.toml",),
        install_hint="brew install gleam",
        family="gleam",
    ),
    "nix": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("nixd",),
                install_hint="nix profile install nixpkgs#nixd",
            ),
            ServerCandidate(
                command=("nil",),
                install_hint="nix profile install nixpkgs#nil",
            ),
        ),
        root_markers=("flake.nix", "default.nix", "shell.nix"),
        install_hint="nix profile install nixpkgs#nixd  # or nixpkgs#nil",
        family="nix",
    ),
    "haskell": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("haskell-language-server-wrapper", "--lsp"),
                install_hint="ghcup install hls",
            ),
            ServerCandidate(
                command=("haskell-language-server", "--lsp"),
                install_hint="ghcup install hls",
            ),
        ),
        workspace_markers=("cabal.project", "stack.yaml"),
        root_markers=("hie.yaml", "*.cabal"),
        install_hint="ghcup install hls",
        family="haskell",
    ),
    "dart": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("dart", "language-server", "--protocol=lsp"),
                install_hint="brew install dart-sdk",
            ),
        ),
        root_markers=("pubspec.yaml",),
        install_hint="brew install dart-sdk",
        family="dart",
    ),
    "scala": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("metals",),
                install_hint="cs install metals",
            ),
        ),
        root_markers=("build.sbt", "build.sc", "build.mill", "pom.xml", "build.gradle"),
        install_hint="cs install metals",
        family="scala",
    ),
    "toml": _LanguageSpec(
        candidates=(
            ServerCandidate(
                command=("taplo", "lsp", "stdio"),
                install_hint="cargo install taplo-cli --locked --features lsp",
            ),
        ),
        root_markers=("taplo.toml", ".taplo.toml"),
        install_hint="cargo install taplo-cli --locked --features lsp",
        family="toml",
    ),
}

_IGNORED_SCAN_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "node_modules",
        "dist",
        "build",
        "target",
        "out",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        ".next",
        ".nuxt",
        ".svelte-kit",
        ".astro",
        ".turbo",
        ".cache",
        ".gradle",
        ".idea",
        ".vscode",
        "vendor",
        "Pods",
        "DerivedData",
        ".zig-cache",
        "zig-out",
        "_build",
        "deps",
        ".elixir_ls",
        ".terraform",
        ".dart_tool",
        "obj",
    }
)

_XCODE_SOURCEKIT_DIRS: tuple[Path, ...] = (
    Path("/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin"),
    Path("/Library/Developer/CommandLineTools/usr/bin"),
)


def normalize_language(language: str) -> str:
    """Normalize a user-supplied language name or alias to its canonical LSP ID."""
    cleaned = language.strip().lower()
    return _LANGUAGE_ALIASES.get(cleaned, cleaned)


def language_for_path(path: Path | str) -> str | None:
    """Return the canonical LSP language ID for ``path``, or ``None`` if unsupported."""
    p = path if isinstance(path, Path) else Path(path)
    lower_name = p.name.lower()
    if (
        lower_name == "dockerfile"
        or lower_name.startswith("dockerfile.")
        or lower_name.endswith(".dockerfile")
        or lower_name == "containerfile"
        or lower_name.startswith("containerfile.")
        or lower_name.endswith(".containerfile")
    ):
        return "dockerfile"
    suffix = p.suffix.lower()
    if not suffix:
        return None
    return LANGUAGE_EXTENSIONS.get(suffix)


def language_family(language: str) -> str:
    """Return a concise human-readable group name for ``language``."""
    canonical = normalize_language(language)
    spec = _CATALOG.get(canonical)
    if spec is not None and spec.family:
        return spec.family
    return canonical


def is_deno_root(project_root: Path | None) -> bool:
    """Return True if ``project_root`` contains a ``deno.json`` or ``deno.jsonc``."""
    if project_root is None:
        return False
    return (project_root / "deno.json").is_file() or (project_root / "deno.jsonc").is_file()


def server_candidates_for_language(
    language: str, project_root: Path | None = None
) -> tuple[ServerCandidate, ...]:
    """Return ordered server candidates for ``language`` at ``project_root``."""
    canonical = normalize_language(language)
    spec = _CATALOG.get(canonical)
    if spec is None:
        return ()
    if canonical in {"typescript", "typescriptreact", "javascript", "javascriptreact"} and is_deno_root(
        project_root
    ):
        return (_DENO_CANDIDATE, *spec.candidates)
    return spec.candidates


def install_hint_for_language(language: str, project_root: Path | None = None) -> str:
    """Return a concise install command hint for ``language``."""
    canonical = normalize_language(language)
    if canonical in {"typescript", "typescriptreact", "javascript", "javascriptreact"} and is_deno_root(
        project_root
    ):
        return _DENO_CANDIDATE.install_hint
    spec = _CATALOG.get(canonical)
    if spec is None:
        return ""
    if spec.install_hint:
        return spec.install_hint
    if spec.candidates:
        return spec.candidates[0].install_hint
    return ""


def _dir_chain(start_dir: Path, workspace_root: Path) -> list[Path]:
    """Return directories from ``start_dir`` up to ``workspace_root`` inclusive."""
    ws = workspace_root.resolve()
    try:
        current = start_dir.resolve()
    except OSError:
        return [ws]
    if not current.is_relative_to(ws):
        return [ws]
    chain: list[Path] = []
    while True:
        chain.append(current)
        if current == ws or current.parent == current:
            break
        current = current.parent
    return chain


def _dir_has_marker(directory: Path, marker: str) -> bool:
    if marker.startswith("*."):
        suffix = marker[1:].lower()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    if entry.name.lower().endswith(suffix):
                        try:
                            if entry.is_file():
                                return True
                        except OSError:
                            continue
        except OSError:
            return False
        return False
    try:
        return (directory / marker).is_file()
    except OSError:
        return False


def _cargo_toml_has_workspace(cargo_toml: Path) -> bool:
    try:
        text = cargo_toml.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    try:
        parsed = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        for line in text.splitlines():
            stripped = line.strip()
            if stripped == "[workspace]" or stripped.startswith("[workspace."):
                return True
        return False
    return isinstance(parsed, dict) and "workspace" in parsed


def detect_project_root(file_path: Path, workspace_root: Path, language: str) -> Path:
    """Detect the project root for ``file_path`` without ever escaping ``workspace_root``."""
    ws = workspace_root.resolve()
    raw = file_path if file_path.is_absolute() else (ws / file_path)
    try:
        resolved = raw.resolve()
    except OSError:
        return ws
    if not resolved.is_relative_to(ws):
        return ws
    start_dir = resolved if resolved.is_dir() else resolved.parent
    chain = _dir_chain(start_dir, ws)
    canonical = normalize_language(language)

    if canonical == "rust":
        # Prefer enclosing Cargo [workspace] root before falling back to nearest Cargo.toml.
        for directory in chain:
            cargo_toml = directory / "Cargo.toml"
            if cargo_toml.is_file() and _cargo_toml_has_workspace(cargo_toml):
                return directory
        for directory in chain:
            if (directory / "Cargo.toml").is_file():
                return directory
        return ws

    spec = _CATALOG.get(canonical)
    if spec is None:
        return ws

    if spec.workspace_markers:
        for directory in chain:
            for marker in spec.workspace_markers:
                if _dir_has_marker(directory, marker):
                    return directory

    if spec.root_markers:
        for directory in chain:
            for marker in spec.root_markers:
                if _dir_has_marker(directory, marker):
                    return directory

    return ws


def _toolchain_dirs(language: str | None = None) -> list[Path]:
    """Return standard developer toolchain binary directories (existing dirs only)."""
    home = Path.home()
    candidates: list[Path] = [
        home / ".local" / "bin",
        home / ".cargo" / "bin",
        home / "go" / "bin",
    ]
    gopath = os.environ.get("GOPATH", "")
    if gopath:
        for entry in gopath.split(os.pathsep):
            entry = entry.strip()
            if entry:
                candidates.append(Path(entry).expanduser() / "bin")
    candidates.extend(
        [
            home / ".deno" / "bin",
            home / ".bun" / "bin",
            home / ".dotnet" / "tools",
            home / ".ghcup" / "bin",
            home / ".mise" / "shims",
            home / ".asdf" / "shims",
            Path("/opt/homebrew/bin"),
            Path("/usr/local/bin"),
        ]
    )
    if sys.platform == "darwin" and (language is None or normalize_language(language) == "swift"):
        candidates.extend(_XCODE_SOURCEKIT_DIRS)

    seen: set[Path] = set()
    existing: list[Path] = []
    for directory in candidates:
        if directory in seen:
            continue
        seen.add(directory)
        try:
            if directory.is_dir():
                existing.append(directory)
        except OSError:
            continue
    return existing


def _find_in_dirs(executable: str, dirs: Iterable[Path]) -> str | None:
    for directory in dirs:
        found = shutil.which(executable, path=str(directory))
        if found:
            return found
    return None


def _project_local_bin_dirs(
    spec: _LanguageSpec, project_root: Path, workspace_root: Path
) -> list[Path]:
    if not spec.local_bin_dirs:
        return []
    dirs: list[Path] = []
    seen: set[Path] = set()
    for ancestor in _dir_chain(project_root, workspace_root):
        for rel_parts in spec.local_bin_dirs:
            candidate = ancestor.joinpath(*rel_parts)
            if candidate in seen:
                continue
            seen.add(candidate)
            try:
                if candidate.is_dir():
                    dirs.append(candidate)
            except OSError:
                continue
    return dirs


def _find_typescript_tsdk(project_root: Path, workspace_root: Path) -> str | None:
    for ancestor in _dir_chain(project_root, workspace_root):
        tsdk = ancestor / "node_modules" / "typescript" / "lib"
        try:
            if tsdk.is_dir():
                return str(tsdk)
        except OSError:
            continue
    return None


def _deep_copy_dict(data: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in data.items():
        if isinstance(value, Mapping):
            out[key] = _deep_copy_dict(value)
        elif isinstance(value, list):
            out[key] = list(value)
        else:
            out[key] = value
    return out


def _build_resolved(
    *,
    language: str,
    executable: str,
    args: tuple[str, ...],
    project_root: Path,
    workspace_root: Path,
    source: BinarySource,
    candidate: ServerCandidate | None,
) -> ResolvedServer:
    init_opts = _deep_copy_dict(candidate.initialization_options) if candidate else {}
    ws_settings = _deep_copy_dict(candidate.workspace_settings) if candidate else {}
    if candidate and candidate.inject_typescript_tsdk:
        tsdk = _find_typescript_tsdk(project_root, workspace_root)
        if tsdk:
            ts_init = init_opts.setdefault("typescript", {})
            if isinstance(ts_init, dict):
                ts_init.setdefault("tsdk", tsdk)
            ts_ws = ws_settings.setdefault("typescript", {})
            if isinstance(ts_ws, dict):
                ts_ws.setdefault("tsdk", tsdk)
    hint = (
        candidate.install_hint
        if candidate and candidate.install_hint
        else install_hint_for_language(language, project_root)
    )
    return ResolvedServer(
        language=language,
        command=(executable, *args),
        project_root=project_root,
        source=source,
        initialization_options=init_opts,
        workspace_settings=ws_settings,
        install_hint=hint,
    )


def _lookup_override(
    canonical: str, overrides: Mapping[str, Sequence[str]] | None
) -> tuple[str, ...] | None:
    if not overrides:
        return None
    normalized_map: dict[str, tuple[str, ...]] = {}
    for raw_key, raw_cmd in overrides.items():
        if not raw_cmd:
            continue
        cmd = tuple(str(part) for part in raw_cmd if str(part))
        if not cmd:
            continue
        norm_key = normalize_language(str(raw_key))
        # Exact key wins over alias if both are present.
        if str(raw_key).strip().lower() == norm_key or norm_key not in normalized_map:
            normalized_map[norm_key] = cmd
    if canonical in normalized_map:
        return normalized_map[canonical]
    for fallback in _OVERRIDE_FALLBACKS.get(canonical, ()):
        if fallback in normalized_map:
            return normalized_map[fallback]
    return None


def resolve_server_command(
    language: str,
    project_root: Path,
    workspace_root: Path,
    *,
    overrides: Mapping[str, Sequence[str]] | None = None,
    use_project_binaries: bool = True,
) -> ResolvedServer | None:
    """Resolve the best language server for ``(language, project_root)``.

    Precedence:
    1. User ``overrides`` (``[lsp.servers]``)
    2. Project-local binaries (``node_modules/.bin``, ``.venv/bin``, ``venv/bin``,
       ``vendor/bin`` walking ``project_root -> workspace_root``) when
       ``use_project_binaries=True``
    3. System ``PATH``
    4. Standard developer toolchain directories (``~/.local/bin``, ``~/.cargo/bin``,
       ``~/go/bin``, ``$GOPATH/bin``, ``~/.deno/bin``, ``~/.bun/bin``,
       ``~/.dotnet/tools``, ``~/.ghcup/bin``, ``~/.mise/shims``, ``~/.asdf/shims``,
       ``/opt/homebrew/bin``, ``/usr/local/bin``, macOS Xcode/CLT ``sourcekit-lsp``)
    """
    canonical = normalize_language(language)
    ws = workspace_root.resolve()
    proj = project_root.resolve()
    if not proj.is_relative_to(ws):
        proj = ws

    spec = _CATALOG.get(canonical)
    candidates = server_candidates_for_language(canonical, proj)

    # 1. Explicit user override.
    override_cmd = _lookup_override(canonical, overrides)
    if override_cmd:
        raw_exe = override_cmd[0]
        expanded = str(Path(raw_exe).expanduser()) if raw_exe.startswith("~") else raw_exe
        if os.sep in expanded or (os.altsep and os.altsep in expanded):
            resolved_exe = expanded
        else:
            resolved_exe = (
                shutil.which(expanded)
                or (
                    _find_in_dirs(expanded, _project_local_bin_dirs(spec, proj, ws))
                    if spec is not None and use_project_binaries
                    else None
                )
                or _find_in_dirs(expanded, _toolchain_dirs(canonical))
                or expanded
            )
        matching_candidate = next(
            (cand for cand in candidates if cand.command[0] == Path(resolved_exe).name),
            None,
        )
        return _build_resolved(
            language=canonical,
            executable=resolved_exe,
            args=override_cmd[1:],
            project_root=proj,
            workspace_root=ws,
            source="override",
            candidate=matching_candidate,
        )

    if spec is None or not candidates:
        return None

    # For Deno projects (nearest root marker is deno.json/deno.jsonc), prefer
    # `deno lsp` across project-local / PATH / toolchain before falling back to
    # Node-oriented JS/TS language servers.
    if (
        canonical in {"typescript", "typescriptreact", "javascript", "javascriptreact"}
        and is_deno_root(proj)
    ):
        deno_exe: str | None = None
        deno_source: BinarySource | None = None
        if use_project_binaries:
            deno_exe = _find_in_dirs("deno", _project_local_bin_dirs(spec, proj, ws))
            if deno_exe:
                deno_source = "project"
        if deno_exe is None:
            deno_exe = shutil.which("deno")
            if deno_exe:
                deno_source = "PATH"
        if deno_exe is None:
            deno_exe = _find_in_dirs("deno", _toolchain_dirs(canonical))
            if deno_exe:
                deno_source = "toolchain"
        if deno_exe is not None and deno_source is not None:
            return _build_resolved(
                language=canonical,
                executable=deno_exe,
                args=_DENO_CANDIDATE.command[1:],
                project_root=proj,
                workspace_root=ws,
                source=deno_source,
                candidate=_DENO_CANDIDATE,
            )
        candidates = spec.candidates

    # 2. Project-local binaries walking project_root -> workspace_root.
    if use_project_binaries:
        local_dirs = _project_local_bin_dirs(spec, proj, ws)
        if local_dirs:
            for candidate in candidates:
                found = _find_in_dirs(candidate.command[0], local_dirs)
                if found:
                    return _build_resolved(
                        language=canonical,
                        executable=found,
                        args=candidate.command[1:],
                        project_root=proj,
                        workspace_root=ws,
                        source="project",
                        candidate=candidate,
                    )

    # 3. System PATH.
    for candidate in candidates:
        found = shutil.which(candidate.command[0])
        if found:
            return _build_resolved(
                language=canonical,
                executable=found,
                args=candidate.command[1:],
                project_root=proj,
                workspace_root=ws,
                source="PATH",
                candidate=candidate,
            )

    # 4. Standard developer toolchain directories.
    tc_dirs = _toolchain_dirs(canonical)
    if tc_dirs:
        for candidate in candidates:
            found = _find_in_dirs(candidate.command[0], tc_dirs)
            if found:
                return _build_resolved(
                    language=canonical,
                    executable=found,
                    args=candidate.command[1:],
                    project_root=proj,
                    workspace_root=ws,
                    source="toolchain",
                    candidate=candidate,
                )

    return None


def detect_workspace_language_samples(
    workspace_root: Path, *, max_files: int = 2000
) -> dict[str, tuple[int, Path]]:
    """Fast BFS workspace scan returning ``{language: (file_count, sample_file)}``.

    Runs in a few milliseconds without spawning subprocesses, skipping ignored
    build/dependency directories and symlinks.
    """
    ws = workspace_root.resolve()
    if not ws.is_dir() or max_files <= 0:
        return {}

    counts: dict[str, int] = {}
    samples: dict[str, Path] = {}
    scanned = 0
    queue: deque[Path] = deque([ws])

    while queue and scanned < max_files:
        directory = queue.popleft()
        try:
            with os.scandir(directory) as entries:
                subdirs: list[Path] = []
                for entry in entries:
                    if scanned >= max_files:
                        break
                    name = entry.name
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            if name not in _IGNORED_SCAN_DIRS:
                                subdirs.append(Path(entry.path))
                            continue
                        if not entry.is_file(follow_symlinks=False):
                            continue
                    except OSError:
                        continue
                    scanned += 1
                    file_path = Path(entry.path)
                    lang = language_for_path(file_path)
                    if lang is None:
                        continue
                    counts[lang] = counts.get(lang, 0) + 1
                    if lang not in samples:
                        samples[lang] = file_path
                subdirs.sort()
                queue.extend(subdirs)
        except OSError:
            continue

    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return {lang: (count, samples[lang]) for lang, count in ordered}


def detect_workspace_languages(
    workspace_root: Path, *, max_files: int = 2000
) -> dict[str, int]:
    """Fast bounded workspace language scan returning ``{language: file_count}``."""
    samples = detect_workspace_language_samples(workspace_root, max_files=max_files)
    return {lang: count for lang, (count, _sample) in samples.items()}
