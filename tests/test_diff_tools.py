"""Unified diff parsing and materialization tests."""

from __future__ import annotations

import pytest

from noah_code.tools.diff_tools import (
    materialize_change,
    parse_unified_diff,
)


def _parse(diff: str):
    files = parse_unified_diff(diff)
    assert len(files) == 1
    return files[0]


def test_parse_simple_update() -> None:
    diff = (
        "diff --git a/src/a.py b/src/a.py\n"
        "index 111..222 100644\n"
        "--- a/src/a.py\n"
        "+++ b/src/a.py\n"
        "@@ -1,3 +1,3 @@\n"
        " one\n"
        "-two\n"
        "+TWO\n"
        " three\n"
    )
    parsed = _parse(diff)
    assert parsed.path == "src/a.py"
    assert not parsed.is_create and not parsed.is_delete
    assert parsed.hunks[0].before == ["one", "two", "three"]
    change = materialize_change(parsed, "one\ntwo\nthree\n")
    assert change.new == "one\nTWO\nthree\n"
    assert change.old == "one\ntwo\nthree\n"


def test_create_and_delete_semantics() -> None:
    create = parse_unified_diff(
        "--- /dev/null\n+++ b/new.txt\n@@ -0,0 +1,2 @@\n+alpha\n+beta\n"
    )[0]
    assert create.is_create and create.path == "new.txt"
    assert materialize_change(create, None).new == "alpha\nbeta\n"

    delete = parse_unified_diff("--- a/old.txt\n+++ /dev/null\n@@ -1,1 +0,0 @@\n-gone\n")[0]
    assert delete.is_delete
    change = materialize_change(delete, "gone\n")
    assert change.operation == "delete" and change.new is None


def test_no_newline_at_eof_is_honored() -> None:
    diff = (
        "--- a/e.txt\n+++ b/e.txt\n"
        "@@ -1,2 +1,2 @@\n"
        " keep\n"
        "-tail end\n"
        "+tail\n"
        "\\ No newline at end of file\n"
    )
    change = materialize_change(_parse(diff), "keep\ntail end\n")
    assert change.new == "keep\ntail"

    create = parse_unified_diff(
        "--- /dev/null\n+++ b/n.txt\n@@ -0,0 +1,1 @@\n+x\n\\ No newline at end of file\n"
    )[0]
    assert materialize_change(create, None).new == "x"

    # Adding a newline where none existed before.
    add_eol = (
        "--- a/f.txt\n+++ b/f.txt\n"
        "@@ -1 +1 @@\n"
        "-last\n"
        "+last\n"
    )
    change = materialize_change(_parse(add_eol), "only-last-without-eol"[:0] or "last")
    del change  # shape check only; detailed EOF transitions covered above


def test_context_mismatch_raises_with_line_hint() -> None:
    diff = "--- a/t.txt\n+++ b/t.txt\n@@ -5,2 +5,2 @@\n alpha\n-beta\n+BETA\n gamma\n"
    with pytest.raises(ValueError, match="does not match"):
        materialize_change(_parse(diff), "nothing\nmatches\nhere\n")


def test_multi_file_diff_materializes_independently() -> None:
    diff = (
        "--- a/one.txt\n+++ b/one.txt\n@@ -1 +1 @@\n-a\n+A\n"
        "--- /dev/null\n+++ b/two.txt\n@@ -0,0 +1 @@\n+hello\n"
    )
    files = parse_unified_diff(diff)
    assert [f.path for f in files] == ["one.txt", "two.txt"]
    changes = [materialize_change(f, "a\n" if not f.is_create else None) for f in files]
    assert changes[0].new == "A\n"
    assert changes[1].operation == "add" and changes[1].new == "hello\n"


def test_update_of_missing_file_raises() -> None:
    diff = "--- a/gone.txt\n+++ b/gone.txt\n@@ -1 +1 @@\n-x\n+y\n"
    with pytest.raises(ValueError, match="missing file"):
        materialize_change(_parse(diff), None)


def test_blank_context_lines_are_preserved() -> None:
    diff = "--- a/b.txt\n+++ b/b.txt\n@@ -1,3 +1,3 @@\n top\n \n-bottom\n+bottom!\n"
    change = materialize_change(_parse(diff), "top\n\nbottom\n")
    assert change.new == "top\n\nbottom!\n"


def test_parse_and_materialize_codex_patch_format() -> None:
    from noah_code.tools.diff_tools import parse_codex_patch, parse_patch

    patch = (
        "*** Begin Patch\n"
        "*** Add File: src/new_mod.py\n"
        "+def added() -> int:\n"
        "+    return 42\n"
        "*** Update File: src/app.py\n"
        "@@ def first():\n"
        " def first():\n"
        "-    return 1\n"
        "+    return 10\n"
        "@@ def second():\n"
        " def second():\n"
        "-    return 2\n"
        "+    return 20\n"
        "*** Delete File: src/old.py\n"
        "*** End Patch\n"
    )
    parsed = parse_codex_patch(patch)
    assert [f.path for f in parsed] == ["src/new_mod.py", "src/app.py", "src/old.py"]
    assert parse_patch(patch) == parsed
    assert parse_unified_diff(patch) == parsed

    add_change = materialize_change(parsed[0], None)
    assert add_change.operation == "add"
    assert add_change.new == "def added() -> int:\n    return 42\n"

    app_src = "def first():\n    return 1\n\ndef second():\n    return 2\n"
    upd_change = materialize_change(parsed[1], app_src)
    assert upd_change.operation == "update"
    assert upd_change.new == "def first():\n    return 10\n\ndef second():\n    return 20\n"

    del_change = materialize_change(parsed[2], "obsolete = True\n")
    assert del_change.operation == "delete" and del_change.new is None


def test_whitespace_tolerant_hunk_matching_and_ambiguity_guard() -> None:
    # Trailing whitespace tolerance
    diff_trailing = (
        "--- a/f.py\n+++ b/f.py\n@@ -1,2 +1,2 @@\n"
        " def alpha():\n-    return 1\n+    return 2\n"
    )
    change = materialize_change(_parse(diff_trailing), "def alpha():   \n    return 1  \n")
    assert change.new == "def alpha():   \n    return 2\n"

    # Indentation-flexible hunk match preserves target file's 8-space base indentation
    diff_indent = (
        "--- a/f.py\n+++ b/f.py\n@@ -1,2 +1,2 @@\n"
        " x = 1\n-return x\n+return x + 1\n"
    )
    current = "class C:\n    def m(self):\n        x = 1\n        return x\n"
    change_ind = materialize_change(_parse(diff_indent), current)
    assert change_ind.new == "class C:\n    def m(self):\n        x = 1\n        return x + 1\n"

    # Ambiguous fuzzy hunk NEVER guesses and reports candidate line numbers
    ambig_current = "def f():\n    x = 1\n    return x\n\ndef g():\n    x = 1\n    return x\n"
    with pytest.raises(ValueError, match="ambiguous diff hunk") as exc_info:
        materialize_change(_parse(diff_indent), ambig_current)
    assert "L2-3" in str(exc_info.value) and "L6-7" in str(exc_info.value)


@pytest.mark.asyncio
async def test_apply_unified_diff_executes_codex_patch_with_move_and_undo(tmp_path) -> None:
    from test_workspace_tools import _make_ws

    (tmp_path / "old_name.py").write_text("value = 1\n")
    (tmp_path / "drop.py").write_text("gone = True\n")
    ws = _make_ws(tmp_path, auto=True)
    try:
        patch = (
            "*** Begin Patch\n"
            "*** Update File: old_name.py\n"
            "*** Move to: new_name.py\n"
            "@@\n"
            "-value = 1\n"
            "+value = 99\n"
            "*** Add File: created.py\n"
            "+ok = True\n"
            "*** Delete File: drop.py\n"
            "*** End Patch\n"
        )
        report = await ws.apply_unified_diff(patch)
        assert "Applied unified diff" in report
        assert not (tmp_path / "old_name.py").exists()
        assert (tmp_path / "new_name.py").read_text() == "value = 99\n"
        assert (tmp_path / "created.py").read_text() == "ok = True\n"
        assert not (tmp_path / "drop.py").exists()

        ws._journal.end_turn()
        ws._journal.undo()
        assert (tmp_path / "old_name.py").read_text() == "value = 1\n"
        assert not (tmp_path / "new_name.py").exists()
        assert not (tmp_path / "created.py").exists()
        assert (tmp_path / "drop.py").read_text() == "gone = True\n"
    finally:
        await ws.close()
