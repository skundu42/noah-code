"""Session persistence tests."""

from __future__ import annotations

import contextlib
import json
import shutil
import sqlite3
import subprocess
from pathlib import Path

import pytest
from nooa.events import Message, Task
from nooa.runtime import EventManager
from nooa.unifiedllm import FakeLLMClient

from noah_code.config import load_config
from noah_code.host import AgentHost
from noah_code.sessions import SessionError, SessionStore
from noah_code.workspace import Workspace
from noah_code.worktree import WorktreeManager, repo_id_for


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


def _init_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-q")
    _git(path, "config", "user.email", "test@example.com")
    _git(path, "config", "user.name", "Test User")
    (path / "README.md").write_text("hello\n")
    _git(path, "add", ".")
    _git(path, "commit", "-q", "-m", "init")
    return path


@pytest.mark.asyncio
async def test_session_meta_and_resume_fields(tmp_path: Path) -> None:
    workspace = Workspace(root=tmp_path.resolve())
    session_dir = tmp_path / "sessions"
    config = load_config(
        workspace.root, cli_overrides={"session_dir": str(session_dir), "auto_approve": True}
    )
    store = SessionStore(config.session_dir)
    host = AgentHost(workspace, config, llm=FakeLLMClient(), store=store)
    meta = await host.start()
    meta.reasoning_effort = "high"
    host.agent.set_mode("plan")
    host.agent.v.model = "fake-model"
    t = host.agent.todos.add("step one")
    host.agent.todos.done(t.id)
    host.agent.engine.add_session_rule(
        __import__("noah_code.config", fromlist=["PermissionRule"]).PermissionRule(
            category="edit", pattern="*.py", action="allow", reason="sess"
        )
    )
    host._persist()
    await host.close()

    meta2 = store.load_meta(meta.session_id)
    assert meta2.mode == "plan"
    assert meta2.reasoning_effort == "high"
    assert meta2.todos
    assert meta2.permission_rules

    host2 = AgentHost(workspace, config, llm=FakeLLMClient(), session_meta=meta2, store=store)
    await host2.start()
    assert host2.agent.mode == "plan"
    assert host2.agent.todos.list_todos()
    assert host2.agent.engine.snapshot_session_rules()
    await host2.close()


@pytest.mark.asyncio
async def test_session_workspace_mismatch(tmp_path: Path) -> None:
    ws1 = Workspace(root=(tmp_path / "a").resolve())
    ws1.root.mkdir()
    ws2 = Workspace(root=(tmp_path / "b").resolve())
    ws2.root.mkdir()
    store = SessionStore(tmp_path / "sessions")
    meta = store.create(ws1, model="m")
    with pytest.raises(SessionError):
        store.verify_workspace(meta, ws2)


def test_old_meta_without_worktree_fields_loads(tmp_path: Path) -> None:
    workspace = Workspace(root=tmp_path.resolve())
    store = SessionStore(tmp_path / "sessions")
    meta = store.create(workspace, model="m")
    path = store.session_dir / meta.session_id / "meta.json"
    data = json.loads(path.read_text())
    data.pop("repo_id", None)
    data.pop("worktree_name", None)
    path.write_text(json.dumps(data))
    loaded = store.load_meta(meta.session_id)
    assert loaded.repo_id == ""
    assert loaded.worktree_name == ""


def test_family_listing_includes_primary_and_copy(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    other = _init_repo(tmp_path / "other")
    store = SessionStore(tmp_path / "data" / "sessions")
    primary = Workspace(root=repo)
    main = store.create(primary, model="m")
    copy = WorktreeManager(repo, tmp_path / "data" / "worktree").create("iso")
    isolated = store.create(
        Workspace(root=copy.directory),
        model="m",
        worktree_name=copy.name,
    )
    outsider = store.create(Workspace(root=other), model="m")

    ids = {item.session_id for item in store.list_sessions(primary)}
    assert main.session_id in ids
    assert isolated.session_id in ids
    assert outsider.session_id not in ids
    named = {item.session_id: item.worktree_name for item in store.list_sessions(primary)}
    assert named[isolated.session_id] == "iso"


def test_verify_workspace_stays_path_identity(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    store = SessionStore(tmp_path / "data" / "sessions")
    copy = WorktreeManager(repo, tmp_path / "data" / "worktree").create("iso")
    meta = store.create(Workspace(root=copy.directory), model="m", worktree_name="iso")
    primary = Workspace(root=repo)
    with pytest.raises(SessionError):
        store.verify_workspace(meta, primary)
    assert store.same_family(meta, primary)


def test_workspace_for_resume_rebinds_to_copy(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    store = SessionStore(tmp_path / "data" / "sessions")
    copy = WorktreeManager(repo, tmp_path / "data" / "worktree").create("iso")
    meta = store.create(Workspace(root=copy.directory), model="m", worktree_name="iso")
    rebound = store.workspace_for_resume(meta, Workspace(root=repo))
    assert rebound.root == copy.directory.resolve()
    assert repo_id_for(rebound.root) == repo_id_for(repo)


def test_workspace_for_resume_missing_path(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    store = SessionStore(tmp_path / "data" / "sessions")
    copy = WorktreeManager(repo, tmp_path / "data" / "worktree").create("iso")
    meta = store.create(Workspace(root=copy.directory), model="m", worktree_name="iso")
    shutil.rmtree(copy.directory)
    with pytest.raises(SessionError, match="worktree missing"):
        store.workspace_for_resume(meta, Workspace(root=repo))


def test_workspace_for_resume_rejects_other_repo(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    other = _init_repo(tmp_path / "other")
    store = SessionStore(tmp_path / "sessions")
    meta = store.create(Workspace(root=repo), model="m")
    with pytest.raises(SessionError, match="belongs to"):
        store.workspace_for_resume(meta, Workspace(root=other))


def test_session_id_cannot_escape_store(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    outside = tmp_path / "outside"
    outside.mkdir()

    with pytest.raises(SessionError, match="invalid session id"):
        store.delete("../outside")

    assert outside.is_dir()


def test_embedded_session_id_must_match_directory(tmp_path: Path) -> None:
    workspace = Workspace(root=tmp_path.resolve())
    store = SessionStore(tmp_path / "sessions")
    meta = store.create(workspace, model="m")
    meta_path = store.session_dir / meta.session_id / "meta.json"
    meta_path.write_text(meta.to_json().replace(meta.session_id, "abcdef123456"))

    with pytest.raises(SessionError, match="embedded id"):
        store.load_meta(meta.session_id)


@pytest.mark.parametrize("payload", ["null", "[]", '"a string"', "123"])
def test_non_object_meta_raises_session_error(tmp_path: Path, payload: str) -> None:
    workspace = Workspace(root=tmp_path.resolve())
    store = SessionStore(tmp_path / "sessions")
    meta = store.create(workspace, model="m")
    (store.session_dir / meta.session_id / "meta.json").write_text(payload)

    with pytest.raises(SessionError, match="damaged session metadata"):
        store.load_meta(meta.session_id)


def test_listing_skips_sessions_with_non_object_meta(tmp_path: Path) -> None:
    good = Workspace(root=(tmp_path / "good").resolve())
    (tmp_path / "good").mkdir()
    store = SessionStore(tmp_path / "sessions")
    healthy = store.create(good, model="m")

    corrupt_dir = store.session_dir / "deadbeefcafe"
    corrupt_dir.mkdir()
    (corrupt_dir / "meta.json").write_text("null")

    ids = [item.session_id for item in store.list_sessions()]
    assert ids == [healthy.session_id]


def test_load_meta_wraps_unreadable_file_as_session_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pathlib import Path as _Path

    workspace = Workspace(root=tmp_path.resolve())
    store = SessionStore(tmp_path / "sessions")
    meta = store.create(workspace, model="m")

    def broken_read_text(self: _Path, *args: object, **kwargs: object) -> str:
        raise OSError("simulated read failure")

    monkeypatch.setattr(_Path, "read_text", broken_read_text)
    with pytest.raises(SessionError, match="cannot read session metadata"):
        store.load_meta(meta.session_id)


def test_session_size_ignores_files_that_vanish_mid_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pathlib import Path as _Path

    workspace = Workspace(root=tmp_path.resolve())
    store = SessionStore(tmp_path / "sessions")
    meta = store.create(workspace, model="m")
    base_size = store.session_size(meta.session_id)

    session_path = store.session_dir / meta.session_id
    original_rglob = session_path.rglob

    def rglob_with_ghost(self: _Path, pattern: str) -> object:
        yield from original_rglob(pattern)
        yield session_path / "ghost.db"

    monkeypatch.setattr(_Path, "rglob", rglob_with_ghost)
    assert store.session_size(meta.session_id) == base_size


def test_load_event_page_is_chronological_and_paginated(tmp_path: Path) -> None:
    workspace = Workspace(root=tmp_path.resolve())
    store = SessionStore(tmp_path / "sessions")
    meta = store.create(workspace, model="m")
    storage = store.open_storage(meta.session_id)
    manager = EventManager(storage.event_backend)
    try:
        for index in range(60):
            event = Task(prompt=f"question {index}") if index % 2 == 0 else Message(
                content=f"answer {index}"
            )
            manager.add(event)

        latest = store.load_event_page(meta.session_id, limit=50)
        older = store.load_event_page(
            meta.session_id,
            before=latest[0].insertion_order,
            limit=50,
        )
    finally:
        storage.close()

    assert len(latest) == 50
    assert len(older) == 10
    assert [record.insertion_order for record in latest] == list(range(10, 60))
    assert [record.insertion_order for record in older] == list(range(10))
    assert latest[-1].payload["content"] == "answer 59"


def test_load_event_page_validates_limit(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")

    with pytest.raises(ValueError, match="between 1 and 200"):
        store.load_event_page("abcdef123456", limit=0)


def test_load_event_page_skips_malformed_json(tmp_path: Path) -> None:
    workspace = Workspace(root=tmp_path.resolve())
    store = SessionStore(tmp_path / "sessions")
    meta = store.create(workspace, model="m")
    storage = store.open_storage(meta.session_id)
    storage.close()
    db_path = store.session_dir / meta.session_id / "session.db"
    with contextlib.closing(sqlite3.connect(db_path)) as connection, connection:
        connection.execute(
            "INSERT INTO events(tag, event_id, event_type, data, insertion_order) "
            "VALUES (?, ?, ?, ?, ?)",
            ("1", "broken", "Message", "{not-json", 0),
        )

    assert store.load_event_page(meta.session_id) == []


def test_open_storage_permission_failure_releases_database_and_session_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SessionStore(tmp_path / "sessions")
    meta = store.create(Workspace(root=tmp_path.resolve()), model="m")
    real_chmod = Path.chmod

    def fail_database_chmod(path: Path, *args, **kwargs):
        if path.name == "session.db":
            raise PermissionError("cannot secure database")
        return real_chmod(path, *args, **kwargs)

    monkeypatch.setattr(Path, "chmod", fail_database_chmod)
    with pytest.raises(SessionError, match="cannot secure database"):
        store.open_storage(meta.session_id)
    monkeypatch.setattr(Path, "chmod", real_chmod)
    # A leaked NOOA storage manager retains the exclusive session lock.
    with store.open_storage(meta.session_id) as storage:
        assert storage is not None


def test_session_store_externalizes_journal_blobs_caches_list_and_cleans_on_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from noah_code import worktree as wt_mod
    from noah_code.checkpoints import CheckpointManager
    from noah_code.snapshots import SnapshotJournal
    from noah_code.worktree import worktree_storage_root

    repo = _init_repo(tmp_path / "repo")
    store = SessionStore(tmp_path / "data" / "sessions")
    ws = Workspace(root=repo)
    meta = store.create(ws, model="m")

    # 1) Content-addressed undo blobs in SessionStore.save_journal / load_journal
    target = repo / "README.md"
    journal = SnapshotJournal()
    journal.begin_turn()
    mut = journal.record_preimage(target)
    target.write_text("updated\n")
    journal.record_postimage(mut, target)
    journal.end_turn()
    store.save_journal(meta.session_id, journal.to_dict())

    raw_sidecar = (store.session_dir / meta.session_id / "journal.json").read_text()
    assert "pre_blob" in raw_sidecar and "pre_bytes_b64" not in raw_sidecar
    blob_files = list(store.blob_dir(meta.session_id).iterdir())
    assert len(blob_files) == 2
    assert all((f.stat().st_mode & 0o777) == 0o600 for f in blob_files)

    restored_journal = SnapshotJournal()
    restored_journal.load_dict(store.load_journal(meta.session_id))
    restored_journal.undo()
    assert target.read_text() == "hello\n"

    # 2) O(1) list_sessions family lookup + cached repo_id_for
    for _ in range(5):
        store.create(ws, model="m")
    wt_mod.repo_id_for.cache_clear()
    git_calls = 0
    real_git = wt_mod._git

    def count_git(cwd: Path, *args: str):
        nonlocal git_calls
        git_calls += 1
        return real_git(cwd, *args)

    monkeypatch.setattr(wt_mod, "_git", count_git)
    listed = store.list_sessions(ws)
    assert len(listed) == 6
    assert git_calls <= 1  # Computed once and cached, never O(N) per session
    monkeypatch.setattr(wt_mod, "_git", real_git)

    # 3) SessionStore.delete cleans up checkpoint refs and retained isolated child worktrees
    cp = CheckpointManager(repo, meta.session_id)
    assert cp.capture("turn 1") is not None
    assert len(cp.list()) == 1

    wt_manager = WorktreeManager(repo, worktree_storage_root(store.session_dir))
    child_id = "112233445566"
    wt_info = wt_manager.create(f"task-{child_id}")
    child_cp = CheckpointManager(wt_info.directory, child_id)
    assert child_cp.capture("child turn") is not None

    with store.open_runtime(meta.session_id) as runtime:
        runtime.set_state(
            "child_sessions",
            {
                child_id: {
                    "id": child_id,
                    "agent": "general",
                    "directory": str(wt_info.directory),
                    "isolated": True,
                    "state": "completed",
                    "result": "ok",
                }
            },
        )

    store.delete(meta.session_id)
    assert cp.list() == []
    assert CheckpointManager(repo, child_id).list() == []
    assert wt_manager.list() == []
    assert not wt_info.directory.exists()


def test_session_store_fork_at_prunes_events_active_tags_and_snapshots(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    store = SessionStore(tmp_path / "sessions")
    ws = Workspace(root=repo)
    meta = store.create(ws, model="gpt-5.2")

    storage = store.open_storage(meta.session_id)
    manager = EventManager(storage.event_backend)
    try:
        manager.add(Task(prompt="turn 1 prompt"))
        manager.add(Message(content="turn 1 reply"))
        manager.add(Task(prompt="turn 2 prompt"))
        manager.add(Message(content="turn 2 reply"))
        manager.add(Task(prompt="turn 3 prompt"))
        manager.add(Message(content="turn 3 reply"))
        storage.save_snapshot_json(json.dumps({"turn": 3}))
    finally:
        storage.close()

    all_events = store.load_all_events(meta.session_id)
    assert len(all_events) == 6
    turn2_order = all_events[2].insertion_order
    turn2_reply_order = all_events[3].insertion_order

    # Fork strictly before turn 2 (positional argument form).
    forked_before = store.fork_at(meta.session_id, turn2_order)
    kept_before = store.load_all_events(forked_before.session_id)
    assert [e.insertion_order for e in kept_before] == [0, 1]
    assert [e.payload.get("prompt") or e.payload.get("content") for e in kept_before] == [
        "turn 1 prompt",
        "turn 1 reply",
    ]
    assert forked_before.journal == {}
    assert not (store.session_dir / forked_before.session_id / "journal.json").exists()

    # Verify NOOA SQLiteStorageManager opens the forked DB with clean active_tags & no stale snapshot.
    with store.open_storage(forked_before.session_id) as forked_storage:
        assert forked_storage.get_latest_snapshot_id() is None
        active_tags = forked_storage.event_backend.active_tags()
        assert len(active_tags) == 2
        replayed = list(forked_storage.event_backend.all_events())
        assert len(replayed) == 2

    # Fork inclusively up_to_event_order (through turn 2 reply) with explicit workspace & title.
    forked_upto = store.fork_at(
        meta.session_id,
        up_to_event_order=turn2_reply_order,
        workspace=ws,
        title="Branch after turn 2",
    )
    assert forked_upto.title == "Branch after turn 2"
    kept_upto = store.load_all_events(forked_upto.session_id)
    assert len(kept_upto) == 4
    assert kept_upto[-1].payload["content"] == "turn 2 reply"

    # Fork before order 0 retains zero events cleanly.
    empty_fork = store.fork_at(meta.session_id, before_event_order=0)
    assert store.load_all_events(empty_fork.session_id) == []

    # Invalid arguments raise ValueError.
    with pytest.raises(ValueError, match="not both"):
        store.fork_at(meta.session_id, before_event_order=2, up_to_event_order=3)
    with pytest.raises(ValueError, match="non-negative"):
        store.fork_at(meta.session_id, before_event_order=-1)


def test_session_store_export_markdown_and_json(tmp_path: Path) -> None:
    from noah_code.checkpoints import CheckpointManager
    from noah_code.sessions import export_session_json, export_session_markdown

    repo = _init_repo(tmp_path / "repo")
    store = SessionStore(tmp_path / "sessions")
    ws = Workspace(root=repo)
    meta = store.create(ws, model="claude-sonnet-4-6", mode="build")
    store.rename(meta.session_id, "Refactor Auth")

    storage = store.open_storage(meta.session_id)
    manager = EventManager(storage.event_backend)
    try:
        manager.add(Task(prompt="Fix token refresh edge case"))
        manager.add(Message(content="Updated `auth.py` with retry guard."))
    finally:
        storage.close()

    # Add a synthetic ToolCallEvent row to test tool-call rendering in exports.
    db_path = store.session_dir / meta.session_id / "session.db"
    with contextlib.closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "INSERT INTO events(tag, event_id, event_type, status, data, insertion_order) "
            "VALUES (?, ?, ?, 'active', ?, ?)",
            (
                "99",
                "ev-tool-1",
                "ToolCallEvent",
                json.dumps(
                    {
                        "name": "execute_python",
                        "arguments": {"code": "await self.ws.read('auth.py')"},
                        "result": {"result_status": "complete"},
                    }
                ),
                10,
            ),
        )

    cp = CheckpointManager(repo, meta.session_id)
    cp.capture("before auth edit")

    md = store.export_session_markdown(meta.session_id)
    assert "# Refactor Auth" in md
    assert f"`{meta.session_id}`" in md
    assert "## User" in md and "Fix token refresh edge case" in md
    assert "## Assistant" in md and "Updated `auth.py` with retry guard." in md
    assert "Tool `execute_python`" in md
    assert "## Checkpoints" in md and "before auth edit" in md

    md_no_tools = export_session_markdown(store, meta.session_id, include_tool_calls=False)
    assert "Tool `execute_python`" not in md_no_tools
    assert "Fix token refresh edge case" in md_no_tools

    raw_json = export_session_json(store, meta.session_id)
    parsed = json.loads(raw_json)
    assert parsed["schema_version"] == 1
    assert parsed["session"]["session_id"] == meta.session_id
    assert parsed["session"]["title"] == "Refactor Auth"
    assert len(parsed["messages"]) == 3
    assert len(parsed["events"]) == 3
    assert len(parsed["checkpoints"]) == 1
    assert parsed["checkpoints"][0]["label"] == "before auth edit"


def test_open_storage_must_exist_refuses_missing_and_typo_without_ghost_files(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path / "sessions")
    ws = Workspace(root=tmp_path.resolve())

    # 1) Nonexistent/typo'd session id fails cleanly without creating directory, DB, or lock file.
    missing_id = "deadbeefcafe"
    with pytest.raises(SessionError, match="session database not found"):
        store.open_storage(missing_id)
    assert not (store.session_dir / missing_id).exists()

    with pytest.raises(SessionError, match="session database not found"):
        store.open_existing_storage(missing_id)
    assert not (store.session_dir / missing_id).exists()

    # 2) Existing session directory/meta without session.db fails under must_exist=True
    # without leaving behind ghost session.db or session.lock files.
    meta = store.create(ws, model="m")
    session_path = store.session_dir / meta.session_id
    assert not (session_path / "session.db").exists()
    with pytest.raises(SessionError, match="session database not found"):
        store.open_storage(meta.session_id, must_exist=True)
    assert not (session_path / "session.db").exists()
    assert not (session_path / "session.lock").exists()

    # 3) Normal open creates session.db; subsequent open_existing_storage succeeds.
    with store.open_storage(meta.session_id) as created:
        assert created is not None
    assert (session_path / "session.db").is_file()
    with store.open_existing_storage(meta.session_id) as reopened:
        assert reopened is not None


def test_session_lock_owner_and_contention_diagnostics(tmp_path: Path) -> None:
    import os
    import socket

    from noah_code.sessions import SessionLockedError, SessionLockOwner

    store = SessionStore(tmp_path / "sessions")
    ws = Workspace(root=tmp_path.resolve())
    meta = store.create(ws, model="m")
    expected_pid = os.getpid()
    expected_host = socket.gethostname()
    expected_label = f"{expected_pid}@{expected_host}"

    # Unlocked before first open.
    assert store.session_lock_owner(meta.session_id) is None
    assert store.session_lock_owner_label(meta.session_id) == ""

    with store.open_storage(meta.session_id):
        owner = store.session_lock_owner(meta.session_id)
        assert isinstance(owner, SessionLockOwner)
        assert owner.session_id == meta.session_id
        assert owner.pid == expected_pid
        assert owner.host == expected_host
        assert owner.active is True
        assert owner.label == expected_label
        assert str(owner) == expected_label
        assert store.session_lock_owner_label(meta.session_id, check_active=True) == expected_label

        # Contention on open_storage / open_existing_storage raises SessionLockedError with pid@host.
        with pytest.raises(SessionLockedError) as open_exc:
            store.open_existing_storage(meta.session_id)
        assert isinstance(open_exc.value, SessionError)
        assert open_exc.value.session_id == meta.session_id
        assert open_exc.value.owner_pid == expected_pid
        assert open_exc.value.owner_host == expected_host
        assert open_exc.value.owner == expected_label
        assert expected_label in str(open_exc.value)

        # Contention on delete also raises SessionLockedError with pid@host.
        with pytest.raises(SessionLockedError) as del_exc:
            store.delete(meta.session_id)
        assert del_exc.value.owner == expected_label
        assert expected_label in str(del_exc.value)

    # Clean close blanks the lock file -> unlocked again.
    assert store.session_lock_owner(meta.session_id) is None
    assert store.session_lock_owner_label(meta.session_id) == ""

    # Remote-host lock record (shared mount) reports active=True and pid@host.
    lock_file = store.session_dir / meta.session_id / "session.lock"
    lock_file.write_text("4242 remote-worker\n", encoding="utf-8")
    remote_owner = store.session_lock_owner(meta.session_id)
    assert remote_owner is not None
    assert remote_owner.pid == 4242
    assert remote_owner.host == "remote-worker"
    assert remote_owner.label == "4242@remote-worker"
    assert remote_owner.active is True

    # Stale local lock record (crashed local process without flock) reports active=False.
    lock_file.write_text(f"999999 {expected_host}\n", encoding="utf-8")
    stale_owner = store.session_lock_owner(meta.session_id)
    assert stale_owner is not None
    assert stale_owner.active is False
    assert store.session_lock_owner(meta.session_id, check_active=True) is None
