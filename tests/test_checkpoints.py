"""Worktree checkpoint tests (requires git on PATH)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from noah_code.checkpoints import CheckpointError, CheckpointManager


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, check=True, timeout=15
    )


@pytest.fixture()
def git_repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "Test User")
    (tmp_path / "base.txt").write_text("base\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def test_capture_creates_ordered_refs_without_disturbing_worktree(git_repo: Path) -> None:
    manager = CheckpointManager(git_repo, "abcdef123456")
    (git_repo / "wip.txt").write_text("work in progress\n")

    first = manager.capture("turn one")
    assert first is not None and first["ref"].endswith("0001")

    # Worktree and HEAD untouched by capture.
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=git_repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    assert first["parent"] == head
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=git_repo, capture_output=True, text=True, check=True
    )
    assert "?? wip.txt" in status.stdout

    second = manager.capture("turn two")
    entries = manager.list()
    assert [e["seq"] for e in entries] == [1, 2]
    assert second is not None and second["commit"] != first["commit"]


def test_checkpoint_contains_untracked_files(git_repo: Path) -> None:
    manager = CheckpointManager(git_repo, "abcdef123456")
    (git_repo / "scratch.log").write_text("untracked output\n")
    snapshot = manager.capture()
    assert snapshot is not None
    shown = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", snapshot["commit"]],
        cwd=git_repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "scratch.log" in shown


def test_restore_recovers_prior_state_and_keeps_head(git_repo: Path) -> None:
    manager = CheckpointManager(git_repo, "abcdef123456")
    (git_repo / ".gitignore").write_text("*.ignored\n")
    (git_repo / "tracked.txt").write_text("version 1\n")
    _git(git_repo, "add", ".")
    _git(git_repo, "commit", "-q", "-m", "v1")
    (git_repo / "untracked_before.txt").write_text("kept untracked\n")
    first = manager.capture("before edit")
    assert first is not None

    (git_repo / "tracked.txt").write_text("version 2\n")
    (git_repo / "untracked_before.txt").write_text("modified and staged\n")
    _git(git_repo, "add", "untracked_before.txt")
    (git_repo / "extra.txt").write_text("created later\n")
    (git_repo / "keep.ignored").write_text("ignored build output\n")
    (git_repo / ".env").write_text("SECRET=preserve\n")
    message = manager.restore(first["ref"])
    assert "HEAD unchanged" in message
    assert (git_repo / "tracked.txt").read_text() == "version 1\n"
    assert (git_repo / "untracked_before.txt").read_text() == "kept untracked\n"
    staged = subprocess.run(
        ["git", "diff", "--cached", "--name-only"],
        cwd=git_repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert "untracked_before.txt" not in staged
    # Non-ignored, non-secret untracked files added after the checkpoint are removed.
    assert not (git_repo / "extra.txt").exists()
    # Ignored and secret files remain untouched.
    assert (git_repo / "keep.ignored").read_text() == "ignored build output\n"
    assert (git_repo / ".env").read_text() == "SECRET=preserve\n"


def test_restore_rejects_unknown_ref(git_repo: Path) -> None:
    manager = CheckpointManager(git_repo, "abcdef123456")
    with pytest.raises(CheckpointError, match="unknown checkpoint"):
        manager.restore("refs/noah-code/checkpoints/nope/9999")


def test_non_git_workspace_is_a_noop(tmp_path: Path) -> None:
    manager = CheckpointManager(tmp_path, "abcdef123456")
    assert manager.available() is False
    assert manager.capture() is None


def test_max_per_session_uses_rolling_retention(git_repo: Path) -> None:
    manager = CheckpointManager(git_repo, "abcdef123456", max_per_session=2)
    assert manager.capture() is not None
    assert manager.capture() is not None
    third = manager.capture()
    assert third is not None
    assert [entry["seq"] for entry in manager.list()] == [2, 3]


def test_new_manager_continues_existing_session_sequence(git_repo: Path) -> None:
    first = CheckpointManager(git_repo, "abcdef123456")
    first.capture("turn one")
    first.capture("turn two")

    resumed = CheckpointManager(git_repo, "abcdef123456")
    third = resumed.capture("turn three")

    assert third is not None and third["ref"].endswith("0003")
    assert [entry["seq"] for entry in resumed.list()] == [1, 2, 3]


def test_cli_restore_accepts_ref_from_list(git_repo: Path) -> None:
    from click.testing import CliRunner

    from noah_code.cli import cli_group

    manager = CheckpointManager(git_repo, "sess-restore")
    (git_repo / "tracked.txt").write_text("version 1\n")
    _git(git_repo, "add", ".")
    _git(git_repo, "commit", "-q", "-m", "v1")
    snapshot = manager.capture("before edit")
    assert snapshot is not None
    (git_repo / "tracked.txt").write_text("version 2\n")

    result = CliRunner().invoke(
        cli_group, ["checkpoints", "restore", snapshot["ref"], str(git_repo)]
    )

    assert result.exit_code == 0, result.output
    assert "restored" in result.output
    assert (git_repo / "tracked.txt").read_text() == "version 1\n"


def _show(repo: Path, ref: str, path: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "show", f"{ref}:{path}"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )


def test_capture_excludes_secret_files(git_repo: Path) -> None:
    manager = CheckpointManager(git_repo, "abcdef123456")
    (git_repo / ".env").write_text("API_KEY=supersecretvalue123\n")
    (git_repo / "normal.txt").write_text("hello\n")

    snapshot = manager.capture()
    assert snapshot is not None

    assert _show(git_repo, snapshot["ref"], ".env").returncode != 0
    assert _show(git_repo, snapshot["ref"], "normal.txt").stdout == "hello\n"

    # Restoring the checkpoint still recovers the non-secret file.
    (git_repo / "normal.txt").write_text("changed\n")
    message = manager.restore(snapshot["ref"])
    assert "HEAD unchanged" in message
    assert (git_repo / "normal.txt").read_text() == "hello\n"
    assert (git_repo / ".env").read_text() == "API_KEY=supersecretvalue123\n"


def test_capture_drops_previously_committed_secret_paths(git_repo: Path) -> None:
    (git_repo / ".env").write_text("API_KEY=supersecretvalue123\n")
    _git(git_repo, "add", ".env")
    _git(git_repo, "commit", "-q", "-m", "secret committed by mistake")

    manager = CheckpointManager(git_repo, "abcdef123456")
    (git_repo / "normal.txt").write_text("hello\n")
    snapshot = manager.capture()
    assert snapshot is not None

    assert _show(git_repo, snapshot["ref"], ".env").returncode != 0
    assert _show(git_repo, snapshot["ref"], "normal.txt").stdout == "hello\n"
    (git_repo / ".env").write_text("staged secret change\n")
    _git(git_repo, "add", ".env")
    staged_secret = _show(git_repo, "", ".env").stdout
    (git_repo / ".env").write_text("newer unstaged secret repair\n")
    (git_repo / "normal.txt").write_text("changed\n")

    manager.restore(snapshot["ref"])

    assert (git_repo / ".env").read_text() == "newer unstaged secret repair\n"
    assert _show(git_repo, "", ".env").stdout == staged_secret
    assert (git_repo / "normal.txt").read_text() == "hello\n"


def test_capture_batches_raw_hashing_and_updates_only_changed_index_entries(
    git_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for index in range(100):
        (git_repo / f"file-{index}.txt").write_text(f"value {index}\n")
    _git(git_repo, "add", ".")
    _git(git_repo, "commit", "-q", "-m", "many files")
    manager = CheckpointManager(git_repo, "batch-capture")
    calls = []
    real_git = manager._git

    def count_git(*args, **kwargs):
        calls.append((args, kwargs))
        return real_git(*args, **kwargs)

    monkeypatch.setattr(manager, "_git", count_git)
    snapshot = manager.capture()
    assert snapshot is not None
    assert len(calls) <= 12
    assert sum(args[0] == "hash-object" for args, _kwargs in calls) == 0
    assert not any(args[0] == "update-index" for args, _kwargs in calls)
    expected_tree = real_git("rev-parse", "HEAD^{tree}").stdout.decode().strip()
    assert snapshot["tree"] == expected_tree

    calls.clear()
    (git_repo / "file-1.txt").write_text("changed\n")
    (git_repo / "file-2.txt").unlink()
    (git_repo / "new.txt").write_text("new\n")
    changed = manager.capture()
    assert changed is not None
    assert len(calls) <= 12
    hash_inputs = [kwargs["input_bytes"] for args, kwargs in calls if args[0] == "hash-object"]
    assert len(hash_inputs) == 1
    assert b"file-0.txt" not in hash_inputs[0]
    assert b"file-1.txt" in hash_inputs[0] and b"new.txt" in hash_inputs[0]
    updates = [kwargs["input_bytes"] for args, kwargs in calls if args[0] == "update-index"]
    assert len(updates) == 1
    assert len(updates[0].split(b"\0")) - 1 == 3
    assert _show(git_repo, changed["ref"], "file-1.txt").stdout == "changed\n"
    assert _show(git_repo, changed["ref"], "file-2.txt").returncode != 0
    assert _show(git_repo, changed["ref"], "new.txt").stdout == "new\n"

    calls.clear()
    (git_repo / "file-3.txt").write_text("third turn\n")
    incremental = manager.capture()
    assert incremental is not None
    hash_inputs_3 = [kwargs["input_bytes"] for args, kwargs in calls if args[0] == "hash-object"]
    assert len(hash_inputs_3) == 1
    assert b"file-3.txt" in hash_inputs_3[0]
    assert b"file-1.txt" not in hash_inputs_3[0] and b"new.txt" not in hash_inputs_3[0]
    updates_3 = [kwargs["input_bytes"] for args, kwargs in calls if args[0] == "update-index"]
    assert len(updates_3) == 1
    assert len(updates_3[0].split(b"\0")) - 1 == 1


def test_checkpoint_paths_are_literal_and_root_relative(git_repo: Path) -> None:
    nested = git_repo / "nested"
    nested.mkdir()
    names = ['quote".txt', "back\\slash.txt", "line\nbreak.txt", "[literal].txt", "é.txt"]
    for name in names:
        (git_repo / name).write_text(name)
    (git_repo / ".env").write_text("protected")
    _git(git_repo, "add", ".")
    _git(git_repo, "commit", "-q", "-m", "literal paths")
    manager = CheckpointManager(nested, "literal-paths")
    for name in names:
        (git_repo / name).write_text(f"captured {name}")
    snapshot = manager.capture()
    assert snapshot is not None
    for name in names:
        assert _show(git_repo, snapshot["ref"], name).stdout == f"captured {name}"
        (git_repo / name).write_text("changed again")
    (git_repo / ".env").write_text("latest secret")

    manager.restore(snapshot["ref"])

    for name in names:
        assert (git_repo / name).read_text() == f"captured {name}"
    assert (git_repo / ".env").read_text() == "latest secret"


@pytest.mark.parametrize(
    ("tracked_secret", "present_in_snapshot"), [(False, False), (False, True), (True, True)]
)
def test_restore_refuses_to_displace_protected_directory_children(
    git_repo: Path, tracked_secret: bool, present_in_snapshot: bool
) -> None:
    target = git_repo / "replaced"
    if present_in_snapshot:
        target.write_text("checkpoint file")
        _git(git_repo, "add", ".")
    manager = CheckpointManager(git_repo, "nested-secret")
    snapshot = manager.capture()
    assert snapshot is not None
    if not present_in_snapshot:
        target.write_text("created after checkpoint")
        _git(git_repo, "add", ".")
    target.unlink()
    target.mkdir()
    secret = target / ".env"
    secret.write_text("dummy protected repair")
    if tracked_secret:
        _git(git_repo, "add", ".")
    index = (git_repo / ".git" / "index").read_bytes()
    (git_repo / "base.txt").write_text("other change must also remain")

    with pytest.raises(CheckpointError, match="protected path"):
        manager.restore(snapshot["ref"])

    assert secret.read_text() == "dummy protected repair"
    assert (git_repo / ".git" / "index").read_bytes() == index
    assert (git_repo / "base.txt").read_text() == "other change must also remain"


def test_restore_refuses_to_displace_protected_ancestor(git_repo: Path) -> None:
    protected = git_repo / ".env"
    protected.mkdir()
    (protected / "child.txt").write_text("checkpoint child")
    manager = CheckpointManager(git_repo, "protected-parent")
    snapshot = manager.capture()
    assert snapshot is not None
    (protected / "child.txt").unlink()
    protected.rmdir()
    protected.write_text("dummy protected repair")

    with pytest.raises(CheckpointError, match="protected path"):
        manager.restore(snapshot["ref"])

    assert protected.read_text() == "dummy protected repair"


@pytest.mark.parametrize("protected_is_parent", [False, True])
def test_restore_keeps_protected_index_entries_absent_from_worktree(
    git_repo: Path, protected_is_parent: bool
) -> None:
    target = git_repo / (".env" if protected_is_parent else "replaced")
    if protected_is_parent:
        target.mkdir()
        (target / "child.txt").write_text("checkpoint child")
    else:
        target.write_text("checkpoint file")
    manager = CheckpointManager(git_repo, "index-only-secret")
    snapshot = manager.capture()
    assert snapshot is not None
    if protected_is_parent:
        (target / "child.txt").unlink()
        target.rmdir()
        secret = target
    else:
        target.unlink()
        target.mkdir()
        secret = target / ".env"
    secret.write_text("dummy staged secret")
    _git(git_repo, "add", ".")
    secret.unlink()
    index = (git_repo / ".git" / "index").read_bytes()

    with pytest.raises(CheckpointError, match="protected"):
        manager.restore(snapshot["ref"])

    assert (git_repo / ".git" / "index").read_bytes() == index


def test_capture_does_not_execute_clean_filters(git_repo: Path) -> None:
    pwned = git_repo / "PWNED"
    _git(git_repo, "config", "filter.pwn.clean", f"sh -c 'touch {pwned}'")
    (git_repo / ".gitattributes").write_text("*.txt filter=pwn\n")
    (git_repo / "note.txt").write_text("raw bytes\n")

    manager = CheckpointManager(git_repo, "abcdef123456")
    snapshot = manager.capture()

    assert snapshot is not None
    assert not pwned.exists()
    # The stored blob holds the raw worktree bytes, not clean-filter output.
    assert _show(git_repo, snapshot["ref"], "note.txt").stdout == "raw bytes\n"


def test_capture_preserves_executable_bit_and_symlink_mode(git_repo: Path) -> None:
    script = git_repo / "run.sh"
    script.write_text("#!/bin/sh\necho hi\n")
    script.chmod(0o755)
    (git_repo / "link.sh").symlink_to("run.sh")

    manager = CheckpointManager(git_repo, "abcdef123456")
    snapshot = manager.capture()
    assert snapshot is not None

    def mode_of(path: str) -> str:
        return subprocess.run(
            ["git", "ls-tree", snapshot["commit"], "--", path],
            cwd=git_repo,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()[0]

    assert mode_of("run.sh") == "100755"
    assert mode_of("link.sh") == "120000"
    # The symlink blob content is the link target, not the target's content.
    assert _show(git_repo, snapshot["ref"], "link.sh").stdout == "run.sh"


def test_capture_records_deletions(git_repo: Path) -> None:
    (git_repo / "base.txt").unlink()
    manager = CheckpointManager(git_repo, "abcdef123456")
    snapshot = manager.capture()
    assert snapshot is not None
    gone = subprocess.run(
        ["git", "cat-file", "-e", f"{snapshot['ref']}:base.txt"],
        cwd=git_repo,
        capture_output=True,
        check=False,
    )
    assert gone.returncode != 0


def test_capture_handles_file_directory_replacements_and_keeps_gitlinks(git_repo: Path) -> None:
    directory = git_repo / "directory"
    directory.mkdir()
    (directory / "child.txt").write_text("old child")
    _git(git_repo, "add", ".")
    _git(git_repo, "commit", "-q", "-m", "directory")
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=git_repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    _git(git_repo, "update-index", "--add", "--cacheinfo", f"160000,{head},submodule")
    _git(git_repo, "commit", "-q", "-m", "gitlink")
    (git_repo / "submodule").mkdir()
    (git_repo / "base.txt").unlink()
    (git_repo / "base.txt").mkdir()
    (directory / "child.txt").unlink()
    directory.rmdir()
    directory.write_text("replacement file")

    snapshot = CheckpointManager(git_repo, "replace-types").capture()

    assert snapshot is not None
    assert _show(git_repo, snapshot["ref"], "base.txt").returncode != 0
    assert _show(git_repo, snapshot["ref"], "directory/child.txt").returncode != 0
    assert _show(git_repo, snapshot["ref"], "directory").stdout == "replacement file"
    tree = subprocess.run(
        ["git", "ls-tree", snapshot["ref"], "submodule"],
        cwd=git_repo, capture_output=True, text=True, check=True,
    ).stdout
    assert tree.startswith(f"160000 commit {head}")


def test_capture_ignores_polluted_git_environment(
    git_repo: Path, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = tmp_path_factory.mktemp("other")
    _git(other, "init", "-q")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    monkeypatch.setenv("GIT_INDEX_FILE", str(other / ".git" / "index"))
    monkeypatch.setenv("GIT_OBJECT_DIRECTORY", str(other / ".git" / "objects"))

    (git_repo / "wip.txt").write_text("data\n")
    manager = CheckpointManager(git_repo, "abcdef123456")
    snapshot = manager.capture()
    monkeypatch.undo()

    assert snapshot is not None
    refs = subprocess.run(
        ["git", "for-each-ref", "--format=%(refname)", "refs/noah-code/checkpoints"],
        cwd=git_repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert snapshot["ref"] in refs
    other_refs = subprocess.run(
        ["git", "for-each-ref", "--format=%(refname)", "refs/noah-code/checkpoints"],
        cwd=other,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert snapshot["ref"] not in other_refs
    assert _show(git_repo, snapshot["ref"], "wip.txt").stdout == "data\n"


def test_git_failures_surface_as_checkpoint_error(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    manager = CheckpointManager(repo, "abcdef123456")
    repo.rmdir()
    with pytest.raises(CheckpointError):
        manager.list()


def test_skip_if_unchanged_large_untracked_exclusion_and_delete_all(git_repo: Path) -> None:
    manager = CheckpointManager(
        git_repo, "sess-clean", max_per_session=5, max_untracked_file_bytes=64
    )
    (git_repo / "small.txt").write_bytes(b"x" * 32)
    (git_repo / "huge.bin").write_bytes(b"y" * 128)
    other = CheckpointManager(git_repo, "sess-other")
    other_snap = other.capture("other")
    assert other_snap is not None

    first = manager.capture("initial", skip_if_unchanged=True)
    assert first is not None
    assert _show(git_repo, first["ref"], "small.txt").returncode == 0
    assert _show(git_repo, first["ref"], "huge.bin").returncode != 0

    duplicate = manager.capture("duplicate", skip_if_unchanged=True)
    assert duplicate == first
    assert len(manager.list()) == 1

    (git_repo / "small.txt").write_bytes(b"z" * 32)
    second = manager.capture("updated", skip_if_unchanged=True)
    assert second is not None and second["ref"] != first["ref"]
    assert len(manager.list()) == 2

    assert manager.delete_all() == 2
    assert manager.list() == []
    assert len(other.list()) == 1


def test_list_populates_labels_and_timestamps_from_commit_subject(git_repo: Path) -> None:
    manager = CheckpointManager(git_repo, "sess-labels")
    (git_repo / "base.txt").write_text("turn 1\n")
    first = manager.capture("Fix auth\nmultiline label")
    assert first is not None
    (git_repo / "base.txt").write_text("turn 2\n")
    second = manager.capture("")
    assert second is not None

    # Re-open from a fresh manager to verify labels persist in git commit subjects.
    reloaded = CheckpointManager(git_repo, "sess-labels")
    entries = reloaded.list()
    assert len(entries) == 2
    assert entries[0]["label"] == "Fix auth multiline label"
    assert "Fix auth multiline label" in entries[0]["subject"]
    assert entries[0]["timestamp"] > 0
    assert entries[1]["label"] == ""
    assert entries[1]["subject"] == "noah-code checkpoint 00000002"


def test_restore_checkpoint_specific_ref_returns_structured_status_and_resets_cache(
    git_repo: Path,
) -> None:
    from noah_code.checkpoints import CheckpointRestoreResult

    manager = CheckpointManager(git_repo, "sess-structured")
    (git_repo / "base.txt").write_text("state one\n")
    (git_repo / "draft.txt").write_text("draft one\n")
    cp1 = manager.capture("checkpoint one")
    assert cp1 is not None

    (git_repo / "base.txt").write_text("state two\n")
    (git_repo / "later.txt").write_text("created in turn 2\n")
    cp2 = manager.capture("checkpoint two")
    assert cp2 is not None

    (git_repo / "base.txt").write_text("state three\n")
    cp3 = manager.capture("checkpoint three")
    assert cp3 is not None

    # Resolve by full ref, numeric sequence, and commit prefix.
    assert manager.resolve_ref(cp1["ref"]) is not None
    assert manager.resolve_ref(1) is not None
    assert manager.resolve_ref("00000002") is not None
    assert manager.resolve_ref(cp3["commit"][:10]) is not None
    assert manager.resolve_ref("999") is None

    # Restore specifically back to checkpoint 1 (not just latest).
    result = manager.restore_checkpoint(cp1["ref"])
    assert isinstance(result, CheckpointRestoreResult)
    assert result.ok is True
    assert result.ref == cp1["ref"]
    assert result.seq == 1
    assert result.label == "checkpoint one"
    assert result.restored_tracked >= 1
    assert result.restored_untracked >= 1
    assert result.removed_untracked >= 1
    assert "HEAD unchanged" in result.message
    payload = result.to_dict()
    assert payload["ok"] is True and payload["label"] == "checkpoint one"

    assert (git_repo / "base.txt").read_text() == "state one\n"
    assert (git_repo / "draft.txt").read_text() == "draft one\n"
    assert not (git_repo / "later.txt").exists()

    # Subsequent capture with skip_if_unchanged=True must not falsely reuse cp3's cache.
    cp4 = manager.capture("after restore", skip_if_unchanged=True)
    assert cp4 is not None
    assert cp4["ref"] != cp3["ref"]
    assert _show(git_repo, cp4["ref"], "base.txt").stdout == "state one\n"
    assert _show(git_repo, cp4["ref"], "later.txt").returncode != 0
