"""Composer @file expansion, async workspace indexing, fuzzy matching, and image attachments."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import pytest

from noah_code.composer import (
    IMAGE_TYPES,
    ExpandedTurn,
    WorkspaceSymbol,
    clear_workspace_index_cache,
    expand_turn,
    fuzzy_match,
    get_cached_workspace_index,
    mention_suggestions,
    mention_suggestions_async,
    mention_text,
    ranked_mention_suggestions,
    refresh_workspace_index_async,
    validate_attachment,
)

PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc```\x00\x00"
    b"\x00\x04\x00\x01\x0d\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


@pytest.fixture(autouse=True)
def _reset_workspace_cache() -> None:
    clear_workspace_index_cache()


def test_expand_turn_inlines_mentioned_text_files(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "auth.py").write_text("def login():\n    return True\n")

    turn = expand_turn("Fix the leak in @src/auth.py", tmp_path)

    assert isinstance(turn, ExpandedTurn)
    assert "Fix the leak in @src/auth.py" in turn.text
    assert "### src/auth.py" in turn.text
    assert "def login():" in turn.text
    assert turn.images == []
    assert turn.paths == [(tmp_path / "src" / "auth.py").resolve()]


def test_expand_turn_attaches_png_via_nooa_image(tmp_path: Path) -> None:
    shot = tmp_path / "bug.png"
    shot.write_bytes(PNG_BYTES)

    turn = expand_turn("What is wrong in @bug.png", tmp_path)

    assert "bug.png" in turn.text
    assert len(turn.images) == 1
    image = turn.images[0]
    assert image.modality == "image"
    assert image.media_type == "image/png"
    assert "def login" not in turn.text


def test_expand_turn_skips_missing_and_secret_paths(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("SECRET=1\n")

    turn = expand_turn("See @.env and @missing.py", tmp_path)

    assert turn.images == []
    assert "SECRET=1" not in turn.text
    assert "missing.py" not in turn.text or "### missing.py" not in turn.text


def test_expand_turn_explicit_attach_paths(tmp_path: Path) -> None:
    shot = tmp_path / "ui.jpeg"
    shot.write_bytes(PNG_BYTES)
    note = tmp_path / "note.txt"
    note.write_text("hello")

    turn = expand_turn("look", tmp_path, attach_paths=[shot, note])

    assert "hello" in turn.text
    assert len(turn.images) == 1
    assert turn.images[0].media_type in IMAGE_TYPES.values()
    assert turn.paths == [shot.resolve(), note.resolve()]


def test_mention_suggestions_match_workspace_files(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "parser.py").write_text("x = 1\n")
    (tmp_path / "src" / "parser_test.py").write_text("x = 2\n")
    (tmp_path / "README.md").write_text("hi\n")

    matches = mention_suggestions(tmp_path, "@src/par")
    assert matches[0] == "src/parser.py"
    assert "src/parser_test.py" in matches
    assert "README.md" not in matches


def test_mention_suggestions_never_include_git_or_vendor_files(tmp_path: Path) -> None:
    (tmp_path / ".git" / "hooks").mkdir(parents=True)
    (tmp_path / ".git" / "config").write_text("[core]\n")
    (tmp_path / ".git" / "hooks" / "config.sample").write_text("#!/bin/sh\n")
    (tmp_path / "node_modules" / "pkg").mkdir(parents=True)
    (tmp_path / "node_modules" / "pkg" / "config.js").write_text("x\n")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "config.cpython-312.pyc").write_text("pyc\n")
    (tmp_path / "config.py").write_text("x = 1\n")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "config.py").write_text("x = 2\n")

    matches = mention_suggestions(tmp_path, "@config")

    assert "config.py" in matches
    assert "src/config.py" in matches
    assert all(
        ".git" not in match and "node_modules" not in match and "__pycache__" not in match
        for match in matches
    )


def test_mention_suggestions_never_call_os_walk_and_prune_excluded_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "main.py").write_text("x = 1\n")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "main.py").write_text("x = 1\n")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("x = 1\n")

    def fail_walk(*_args, **_kwargs):
        raise AssertionError("synchronous os.walk must never be called")

    monkeypatch.setattr(os, "walk", fail_walk)

    scanned_dirs: list[Path] = []
    real_scandir = os.scandir

    def recording_scandir(path="."):
        scanned_dirs.append(Path(path))
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", recording_scandir)

    assert mention_suggestions(tmp_path, "@main.py") == ["src/main.py"]
    assert scanned_dirs
    assert not any(".git" in p.parts or "node_modules" in p.parts for p in scanned_dirs)


def test_mention_suggestions_cache_scans_once_per_ttl_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "alpha.py").write_text("x = 1\n")
    scans = 0
    from noah_code import composer as composer_mod

    real_scan = composer_mod._scan_workspace_index

    def counting_scan(root: Path):
        nonlocal scans
        scans += 1
        return real_scan(root)

    monkeypatch.setattr(composer_mod, "_scan_workspace_index", counting_scan)

    assert mention_suggestions(tmp_path, "@alpha") == ["alpha.py"]
    assert mention_suggestions(tmp_path, "@alpha.") == ["alpha.py"]
    assert scans == 1

    # New files stay invisible until the cached listing expires.
    (tmp_path / "alphabet.py").write_text("x = 2\n")
    assert "alphabet.py" not in mention_suggestions(tmp_path, "@alpha")
    assert scans == 1

    monkeypatch.setattr("noah_code.composer._SUGGESTION_CACHE_TTL", 0.0)
    assert "alphabet.py" in mention_suggestions(tmp_path, "@alpha")
    assert scans == 2


def test_fallback_walk_respects_gitignore_and_keeps_dot_directories_discoverable(
    tmp_path: Path,
) -> None:
    (tmp_path / ".gitignore").write_text("ignored_dir/\n*.log\n")
    (tmp_path / "ignored_dir").mkdir()
    (tmp_path / "ignored_dir" / "secret_build.py").write_text("x = 1\n")
    (tmp_path / "debug.log").write_text("log\n")
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    (tmp_path / ".github" / "workflows" / "ci.yml").write_text("name: CI\n")
    (tmp_path / ".noah-code").mkdir()
    (tmp_path / ".noah-code" / "config.toml").write_text("[ui]\n")
    (tmp_path / ".noah-code" / "mcp.json").write_text('{"token":"secret"}\n')
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude" / "CLAUDE.md").write_text("# Instructions\n")

    all_files = mention_suggestions(tmp_path, "@", limit=20)
    assert ".github/workflows/ci.yml" in all_files
    assert ".noah-code/config.toml" in all_files
    assert ".claude/CLAUDE.md" in all_files
    assert "ignored_dir/secret_build.py" not in all_files
    assert "debug.log" not in all_files
    assert ".noah-code/mcp.json" not in all_files


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True)


@pytest.mark.asyncio
async def test_git_index_async_refresh_zero_sync_walk_and_dot_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _init_git_repo(tmp_path)
    (tmp_path / ".gitignore").write_text("ignored.txt\nbuild_out/\n")
    (tmp_path / "ignored.txt").write_text("ignore me\n")
    (tmp_path / "build_out").mkdir()
    (tmp_path / "build_out" / "artifact.py").write_text("gen\n")
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    (tmp_path / ".github" / "workflows" / "test.yml").write_text("name: test\n")
    (tmp_path / ".noah-code").mkdir()
    (tmp_path / ".noah-code" / "MEMORY.md").write_text("note\n")
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude" / "settings.json").write_text("{}\n")
    (tmp_path / "src" / "noah_code" / "ui").mkdir(parents=True)
    (tmp_path / "src" / "noah_code" / "ui" / "textual_app.py").write_text("class App: pass\n")
    (tmp_path / "src" / "noah_code" / "tools").mkdir(parents=True)
    (tmp_path / "src" / "noah_code" / "tools" / "task_tools.py").write_text("pass\n")

    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)

    # Modify one tracked file so git-modified boosting applies.
    (tmp_path / "src" / "noah_code" / "tools" / "task_tools.py").write_text("x = 42\n")

    def fail_walk(*_args, **_kwargs):
        raise AssertionError("os.walk must never run on the UI thread")

    monkeypatch.setattr(os, "walk", fail_walk)

    # Cold non-blocking call returns immediately without blocking on disk.
    cold = ranked_mention_suggestions(tmp_path, "@tapp", non_blocking=True)
    assert cold == []

    # Async refresh populates the warm git index off the UI thread.
    snapshot = await refresh_workspace_index_async(tmp_path)
    assert snapshot.source == "git"
    assert get_cached_workspace_index(tmp_path) is snapshot
    assert ".github/workflows/test.yml" in snapshot.files
    assert ".noah-code/MEMORY.md" in snapshot.files
    assert ".claude/settings.json" in snapshot.files
    assert "ignored.txt" not in snapshot.files
    assert "build_out/artifact.py" not in snapshot.files
    assert "src/noah_code/tools/task_tools.py" in snapshot.git_modified

    # Warm cache hit returns immediately with zero blocking I/O.
    warm = ranked_mention_suggestions(tmp_path, "@tapp", non_blocking=True)
    assert warm
    assert warm[0].label == "src/noah_code/ui/textual_app.py"
    assert warm[0].kind == "file"
    # Highlight indices point to exact 't', 'a', 'p', 'p' characters in insertion.
    highlighted = "".join(warm[0].insertion[i] for i in warm[0].matched_indices).lower()
    assert highlighted == "tapp"

    # Async wrapper also works cleanly end-to-end.
    async_hits = await mention_suggestions_async(tmp_path, "@task")
    assert async_hits[0].label == "src/noah_code/tools/task_tools.py"
    assert "modified" in async_hits[0].hint


def test_fuzzy_match_scores_basename_and_subsequence_alignment() -> None:
    target = "src/noah_code/ui/textual_app.py"
    match = fuzzy_match("tapp", target)
    assert match is not None
    assert "".join(target[i] for i in match.indices).lower() == "tapp"
    # 't' aligns at basename start (textual_app.py), not earlier chars.
    assert match.indices[0] == target.index("textual_app.py")

    # Non-subsequence returns None.
    assert fuzzy_match("zzz", target) is None

    # Exact prefix / tighter path outranks noisy longer path.
    tight = fuzzy_match("parser", "src/parser.py")
    loose = fuzzy_match("parser", "docs/notes/p_a_r_s_e_r_notes_extra.md")
    assert tight is not None and loose is not None
    assert tight.score > loose.score


def test_ranked_mentions_boost_git_modified_and_recent_files(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "alpha_one.py").write_text("1\n")
    (tmp_path / "src" / "alpha_two.py").write_text("2\n")
    (tmp_path / "src" / "alpha_three.py").write_text("3\n")

    mod_ranked = ranked_mention_suggestions(
        tmp_path,
        "@alpha",
        git_modified={"src/alpha_three.py"},
    )
    assert mod_ranked[0].label == "src/alpha_three.py"
    assert mod_ranked[0].hint == "modified"

    recent_ranked = ranked_mention_suggestions(
        tmp_path,
        "@alpha",
        recent_files=["src/alpha_two.py"],
    )
    assert recent_ranked[0].label == "src/alpha_two.py"
    assert recent_ranked[0].hint == "recent"


def test_ranked_mentions_support_agents_and_symbols(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "review.py").write_text("def review_pr(): pass\n")

    # @agent suggestions alongside @file suggestions
    mixed = ranked_mention_suggestions(
        tmp_path,
        "@rev",
        agents=[("reviewer", "Read-only code reviewer"), "explorer"],
    )
    kinds = {item.kind for item in mixed}
    assert "agent" in kinds
    assert "file" in kinds
    agent_hit = next(item for item in mixed if item.kind == "agent")
    assert agent_hit.insertion == "@reviewer"
    assert agent_hit.hint == "agent"
    assert "".join(agent_hit.insertion[i] for i in agent_hit.matched_indices).lower() == "rev"

    # @sym: workspace symbol suggestions via callback
    def provider(query: str) -> list[WorkspaceSymbol]:
        symbols = [
            WorkspaceSymbol("ThemePickerModal", "class", "src/noah_code/ui/theme_picker.py", 71),
            WorkspaceSymbol("fuzzy_match", "function", "src/noah_code/composer.py", 120),
        ]
        return [s for s in symbols if not query or query.lower() in s.name.lower()]

    sym_hits = ranked_mention_suggestions(
        tmp_path,
        "@sym:Theme",
        symbol_provider=provider,
    )
    assert len(sym_hits) == 1
    assert sym_hits[0].kind == "symbol"
    assert sym_hits[0].insertion == "@sym:ThemePickerModal"
    assert sym_hits[0].hint == "src/noah_code/ui/theme_picker.py:71"
    assert "".join(sym_hits[0].insertion[i] for i in sym_hits[0].matched_indices) == "Theme"

    # Broken symbol provider must never crash completion.
    def broken_provider(_q: str) -> list[WorkspaceSymbol]:
        raise RuntimeError("lsp crashed")

    assert ranked_mention_suggestions(tmp_path, "@sym:foo", symbol_provider=broken_provider) == []


def test_attachments_resolve_absolute_symlinks_and_parent_paths(tmp_path: Path) -> None:
    workspace = tmp_path / "project"
    workspace.mkdir()
    secret = tmp_path / "outside.txt"
    secret.write_text("private content")
    link = workspace / "link.txt"
    link.symlink_to(secret)
    env = workspace / ".env"
    env.write_text("TOKEN=private")
    (workspace / "env.txt").symlink_to(env)

    turn = expand_turn("review", workspace, attach_paths=[link, workspace / ".." / "outside.txt"])
    assert turn.text == "review"
    assert not turn.paths
    assert mention_suggestions(workspace, "@link") == []
    assert mention_suggestions(workspace, "@env") == []


def test_image_attachments_share_the_file_limit(tmp_path: Path) -> None:
    images = [tmp_path / f"image-{index}.png" for index in range(10)]
    for path in images:
        path.write_bytes(PNG_BYTES)

    turn = expand_turn("review", tmp_path, attach_paths=images)
    assert len(turn.images) == len(turn.paths) == 8
    assert "image-8.png" not in turn.text


def test_text_attachment_reads_only_inline_budget(tmp_path: Path, monkeypatch) -> None:
    from io import StringIO

    path = tmp_path / "large.txt"
    path.touch()

    class BoundedRead(StringIO):
        def read(self, size=-1):
            assert size == 8_001
            return super().read(size)

    monkeypatch.setattr(Path, "open", lambda *_args, **_kwargs: BoundedRead("x" * 50_000))
    turn = expand_turn("@large.txt", tmp_path)
    assert "x" * 8_000 in turn.text
    assert "x" * 8_001 not in turn.text
    assert "truncated" in turn.text


def test_quoted_mentions_support_spaces_and_unicode(tmp_path: Path) -> None:
    path = tmp_path / "design notes 雪.txt"
    path.write_text("the actual file")
    turn = expand_turn(f"Read {mention_text(path.name)}", tmp_path)
    assert turn.paths == [path]
    assert "the actual file" in turn.text


def test_suggestions_prioritize_path_matches_before_basename_matches(tmp_path: Path) -> None:
    for directory in ("a", "b", "src"):
        (tmp_path / directory).mkdir()
        (tmp_path / directory / "main.py").write_text("pass")

    assert mention_suggestions(tmp_path, "@src/main", limit=1) == ["src/main.py"]
    assert mention_suggestions(tmp_path, "@src/main", limit=0) == []


def test_clipboard_temp_png_allowed_while_arbitrary_external_files_stay_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_temp = tmp_path / "sys-temp"
    fake_temp.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(fake_temp))

    valid_clip = fake_temp / "noah-clipboard-shot1.png"
    valid_clip.write_bytes(PNG_BYTES)
    os.chmod(valid_clip, 0o600)

    resolved = validate_attachment(valid_clip, workspace)
    assert resolved == valid_clip.resolve()

    turn = expand_turn(f"Inspect {mention_text(str(valid_clip))}", workspace)
    assert len(turn.images) == 1
    assert turn.paths == [valid_clip.resolve()]
    assert "noah-clipboard-shot1.png" in turn.text

    # Arbitrary external image in temp without prefix must be rejected.
    unprefixed = fake_temp / "screenshot.png"
    unprefixed.write_bytes(PNG_BYTES)
    os.chmod(unprefixed, 0o600)
    assert expand_turn(f"Inspect {mention_text(str(unprefixed))}", workspace).images == []

    # Permissive file mode (0644) must be rejected.
    world_readable = fake_temp / "noah-clipboard-open.png"
    world_readable.write_bytes(PNG_BYTES)
    os.chmod(world_readable, 0o644)
    assert expand_turn(f"Inspect {mention_text(str(world_readable))}", workspace).images == []
    with pytest.raises(ValueError, match="outside workspace"):
        validate_attachment(world_readable, workspace)

    # Non-image file with clipboard prefix must be rejected.
    text_clip = fake_temp / "noah-clipboard-secret.txt"
    text_clip.write_text("do not inline")
    os.chmod(text_clip, 0o600)
    turn_txt = expand_turn(f"Read {mention_text(str(text_clip))}", workspace)
    assert "do not inline" not in turn_txt.text
    assert turn_txt.paths == []

    # Symlink with clipboard prefix must be rejected.
    outside_target = tmp_path / "outside.png"
    outside_target.write_bytes(PNG_BYTES)
    os.chmod(outside_target, 0o600)
    symlink_clip = fake_temp / "noah-clipboard-link.png"
    symlink_clip.symlink_to(outside_target)
    assert expand_turn(f"Inspect {mention_text(str(symlink_clip))}", workspace).images == []

    # Wrong owner UID must be rejected.
    if hasattr(os, "getuid"):
        monkeypatch.setattr(os, "getuid", lambda: valid_clip.stat().st_uid + 1)
        assert expand_turn(f"Inspect {mention_text(str(valid_clip))}", workspace).images == []
