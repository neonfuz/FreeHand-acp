"""Per-turn snapshots and /undo."""
from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

import pytest
from fakes import FakeResponses, call, developer_texts, say
from repl_driver import Driver, wait_until
from freehand import session
from freehand.snapshots import SnapshotBlocked, SnapshotConflict, SnapshotError, Snapshots, ignores_case


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout


def test_ignores_case_matches_the_file_system(tmp_path):
    (tmp_path / "Foo.txt").write_text("x")
    assert ignores_case(tmp_path) == (tmp_path / "fOO.TXT").exists()
    (tmp_path / "Foo.txt").unlink()
    assert ignores_case(tmp_path) == (tmp_path.parent / tmp_path.name.swapcase()).exists()
    assert not ignores_case(tmp_path / "missing")


def test_undo_keeps_a_file_renamed_only_in_case_where_the_work_tree_ignores_case(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "Foo.txt").write_text("keep me")
    if not ignores_case(work):
        pytest.skip("needs a work tree that ignores case (a Windows drive in WSL, macOS)")
    (tmp_path / "session").mkdir()
    snaps = Snapshots(tmp_path / "session", work)
    assert snaps.checkpoint("rename")
    # The repository as it is under a case-sensitive FREEHAND_HOME (the WSL case); macOS's git init would say true.
    git(work, f"--git-dir={snaps.git_dir}", "config", "core.ignorecase", "false")
    (work / "Foo.txt").rename(work / "tmp.txt")
    (work / "tmp.txt").rename(work / "foo.txt")
    snaps.undo()
    assert [p.read_text() for p in work.iterdir()] == ["keep me"]


def test_undo_restores_modified_deleted_and_removes_added_files(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "a.txt").write_text("a1")
    (work / "b.txt").write_text("b1")
    snaps = Snapshots(tmp_path / "session", work)
    (tmp_path / "session").mkdir()
    assert snaps.checkpoint("edit things")
    (work / "a.txt").write_text("a2")
    (work / "b.txt").unlink()
    (work / "new" / "deep").mkdir(parents=True)
    (work / "new" / "deep" / "c.txt").write_text("c")
    assert sorted(snaps.changes_since(snaps.entries()[-1]["commit"])) == [
        ("A", "new/deep/c.txt"), ("D", "b.txt"), ("M", "a.txt")]
    last, done = snaps.undo()
    assert last["label"] == "edit things" and len(done) == 3
    assert (work / "a.txt").read_text() == "a1" and (work / "b.txt").read_text() == "b1"
    assert not (work / "new").exists() and snaps.entries() == []


def test_a_diff_names_a_file_with_chinese_in_its_name_as_it_is(tmp_path):
    work = tmp_path / "work"
    (work / "docs").mkdir(parents=True)
    (tmp_path / "session").mkdir()
    snaps = Snapshots(tmp_path / "session", work)
    assert snaps.checkpoint("write docs")
    (work / "docs" / "说明.md").write_text("这个文件\n", encoding="utf-8")
    d = snaps.diff(snaps.entries()[-1]["commit"])
    assert [f["path"] for f in d["files"]] == ["docs/说明.md"]
    assert "b/docs/说明.md" in d["patch"] and "\\350" not in d["patch"]      # git quotes it as "\350\257…" else


def test_snapshots_never_touch_the_projects_own_repository(tmp_path):
    work = tmp_path / "repo"
    work.mkdir()
    git(work, "init", "-q")
    (work / ".gitignore").write_text("build/\n")
    (work / "a.txt").write_text("a1")
    git(work, "add", "-A")
    git(work, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    (work / "staged.txt").write_text("s")
    git(work, "add", "staged.txt")
    head, status = git(work, "rev-parse", "HEAD"), git(work, "status", "--porcelain")
    (tmp_path / "session").mkdir()
    snaps = Snapshots(tmp_path / "session", work)
    snaps.checkpoint("turn 1")
    (work / "build").mkdir()
    (work / "build" / "out.bin").write_text("ignored output")
    (work / "a.txt").write_text("a2")
    snaps.undo()
    assert (work / "a.txt").read_text() == "a1"
    assert (work / "build" / "out.bin").read_text() == "ignored output"        # ignored: not snapshotted, not undone
    assert git(work, "rev-parse", "HEAD") == head and git(work, "status", "--porcelain") == status


def test_two_undos_go_back_two_turns(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (tmp_path / "session").mkdir()
    snaps = Snapshots(tmp_path / "session", work)
    (work / "f.txt").write_text("v1")
    snaps.checkpoint("one")
    (work / "f.txt").write_text("v2")
    snaps.checkpoint("two")
    (work / "f.txt").write_text("v3")
    snaps.undo()
    assert (work / "f.txt").read_text() == "v2"
    snaps.undo()
    assert (work / "f.txt").read_text() == "v1"
    assert snaps.undo() is None


def test_undo_is_off_in_the_home_directory(tmp_path):
    snaps = Snapshots(tmp_path, Path.home())
    assert snaps.disabled and snaps.checkpoint("x") is None


def test_undo_command_in_the_repl_restores_files_and_tells_the_model(tmp_path):
    work = tmp_path / "project"
    work.mkdir()
    (work / "keep.txt").write_text("original")
    srv = FakeResponses([[call("bash", 1, command="echo changed > keep.txt && echo new > added.txt")], [say("Done.")],
                         [say("Understood.")]])
    try:
        session.save_setting("api_base", srv.url)
        drv = Driver(session.create(work, interactive=True), work)
        drv.turn("change the files")
        assert (work / "keep.txt").read_text() == "changed\n"
        drv.send("/undo\r")
        wait_until(lambda: "Restore the files" in drv.out, what="the undo question")
        time.sleep(0.3)
        drv.send("\x1b[B\r")                                 # the picker starts on "No, keep them": down, Enter
        wait_until(lambda: "Undone: 2 files restored" in drv.out, what="the undo")
        drv.turn("what now?")
        drv.quit()
    finally:
        srv.close()
    assert (work / "keep.txt").read_text() == "original" and not (work / "added.txt").exists()
    assert re.search(r"remove \(added\) +added\.txt", drv.out) and re.search(r"restore +keep\.txt", drv.out)
    notes = developer_texts(srv.requests[2]["input"])
    assert any("the user undid the file changes" in t and "keep.txt" in t for t in notes)


def test_undo_in_the_repl_asks_before_overwriting_an_edit_and_the_next_undo_puts_it_back(tmp_path):
    work = tmp_path / "project"
    work.mkdir()
    (work / "keep.txt").write_text("original\n")
    srv = FakeResponses([[call("bash", 1, command="echo changed > keep.txt")], [say("Done.")], [say("Understood.")]])
    try:
        session.save_setting("api_base", srv.url)
        drv = Driver(session.create(work, interactive=True), work)
        drv.turn("change the file")
        (work / "keep.txt").write_text("mine\n")
        drv.send("/undo\r")
        wait_until(lambda: "Restore the files" in drv.out, what="the undo question")
        time.sleep(0.3)
        drv.send("\x1b[B\r")
        wait_until(lambda: "keep.txt changed after the agent edited it, in the same places" in drv.out,
                   what="the conflict, then the overwrite question")
        time.sleep(0.3)
        drv.send("\x1b[B\r")                                 # "No, keep my changes" first: down, Enter
        wait_until(lambda: "Undone: 1 file restored" in drv.out, what="the forced undo")
        assert (work / "keep.txt").read_text() == "original\n"
        drv.send("/undo\r")
        time.sleep(0.6)                                      # the put-back question
        drv.send("\x1b[B\r")
        wait_until(lambda: "Put back 1 file" in drv.out, what="the put-back")
        drv.turn("what now?")
        drv.quit()
    finally:
        srv.close()
    assert (work / "keep.txt").read_text() == "mine\n"
    notes = developer_texts(srv.requests[2]["input"])
    assert any("put back their own changes to these files: keep.txt" in t for t in notes)


def test_large_files_and_what_can_be_made_again_are_left_out_and_stay_out(tmp_path, monkeypatch):
    from freehand import snapshots
    monkeypatch.setattr(snapshots, "MAX_FILE_BYTES", 1000)
    work = tmp_path / "work"
    (work / "node_modules" / "x").mkdir(parents=True)
    (work / "node_modules" / "x" / "index.js").write_text("module")
    (work / "data [1].bin").write_bytes(b"x" * 5000)                    # a name with glob characters in it
    (work / "code.py").write_text("print(1)")
    (tmp_path / "session").mkdir()
    snaps = Snapshots(tmp_path / "session", work)
    commit = snaps.checkpoint("first")
    tracked = subprocess.run(["git", f"--git-dir={snaps.git_dir}", "ls-tree", "-r",
                              "--name-only", commit], capture_output=True, text=True).stdout.split()
    assert tracked == ["code.py"]
    (work / "data [1].bin").write_bytes(b"small now")                    # shrunk: still not a "new" file to undo
    (work / "code.py").write_text("print(2)")
    assert snaps.changes_since(commit) == [("M", "code.py")]
    snaps.undo()
    assert (work / "data [1].bin").read_bytes() == b"small now" and (work / "code.py").read_text() == "print(1)"


def test_a_nested_repository_with_no_commit_yet_is_left_out_and_undo_stays_on(tmp_path):
    work = tmp_path / "work"
    (work / "docs").mkdir(parents=True)
    git(work / "docs", "init", "-q")                                   # no commit yet: `git add -A` fails on it
    (work / "docs" / "notes.md").write_text("draft")
    (work / "lib").mkdir()
    git(work / "lib", "init", "-q")
    (work / "lib" / "a.txt").write_text("a")
    git(work / "lib", "add", "a.txt")
    git(work / "lib", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "one")
    (work / "code.py").write_text("print(1)")
    (tmp_path / "session").mkdir()
    snaps = Snapshots(tmp_path / "session", work)
    commit = snaps.checkpoint("first")
    assert commit and snaps.disabled is None
    tracked = subprocess.run(["git", f"--git-dir={snaps.git_dir}", "ls-tree", "-r", "--name-only", commit],
                             capture_output=True, text=True).stdout.split()
    assert tracked == ["code.py", "lib"]                               # one with commits stays a gitlink
    (work / "code.py").write_text("print(2)")
    (work / "docs" / "notes.md").write_text("edited")
    (work / "fresh").mkdir()                                           # made during the turn: undo leaves it be
    git(work / "fresh", "init", "-q")
    (work / "fresh" / "f.txt").write_text("f")
    assert snaps.changes_since(commit) == [("M", "code.py")]
    assert snaps.checkpoint("second") and snaps.disabled is None
    snaps.undo()
    snaps.undo()
    assert (work / "code.py").read_text() == "print(1)"
    assert (work / "docs" / "notes.md").read_text() == "edited" and (work / "lib" / "a.txt").read_text() == "a"
    assert (work / "fresh" / "f.txt").read_text() == "f"


def test_the_first_model_call_does_not_wait_for_the_snapshot_but_commands_do(tmp_path, monkeypatch):
    from freehand import control, snapshots
    monkeypatch.setattr(snapshots, "TOOL_WAIT_S", 10)
    real = snapshots.Snapshots.checkpoint
    taken = {}

    def slow(self, label):
        time.sleep(1.0)
        commit = real(self, label)
        taken["at"] = time.time()
        return commit
    monkeypatch.setattr(snapshots.Snapshots, "checkpoint", slow)
    srv = FakeResponses([[call("bash", 1, command="echo new > made.txt")], [say("made")]])
    asked = []
    work = tmp_path / "project"
    work.mkdir()
    try:
        session.save_setting("api_base", srv.url)
        d = session.create(work, interactive=True)
        c = control.Controller(d, work)
        c.agent.observer = lambda kind, data: asked.append((kind, time.time())) if kind == "model_call" else None
        c.send("make a file")
        wait_until(lambda: not c.busy, what="the turn")
    finally:
        srv.close()
    first_call = asked[0][1]
    assert first_call < taken["at"]                                       # the model was asked while it was taken
    assert (work / "made.txt").exists()
    assert c.undo()["files"] == [{"status": "A", "path": "made.txt"}]    # and the command came after it
    assert not (work / "made.txt").exists()


def objects_in(git_dir: Path) -> int:
    return sum(1 for p in (git_dir / "objects").rglob("*") if p.is_file() and len(p.parent.name) == 2)


def test_sessions_in_one_folder_share_one_store_and_a_repository_lends_its_objects(tmp_path):
    work = tmp_path / "repo"
    work.mkdir()
    git(work, "init", "-q")
    # Borrowing is only possible when the bytes match the Git blob (not a CRLF conversion of it).
    for k in range(20):
        (work / f"f{k}.py").write_text(f"print({k})\n" * 50, newline="\n")
    git(work, "add", "-A")
    git(work, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init")
    project_objects = objects_in(work / ".git")
    (work / "f0.py").write_text("changed\n")                            # not committed: this one is stored
    status = git(work, "status", "--porcelain")
    one, two = tmp_path / "s1", tmp_path / "s2"
    one.mkdir(), two.mkdir()
    a, b = Snapshots(one, work), Snapshots(two, work)
    assert a.git_dir == b.git_dir and not (one / "snapshots.git").exists()
    assert a.checkpoint("first")
    assert (a.git_dir / "objects" / "info" / "alternates").read_text().strip() == str((work / ".git" / "objects").resolve())
    stored = objects_in(a.git_dir)
    assert stored <= 4                                                  # the changed file, a tree, a commit: no copies
    assert b.checkpoint("second session")
    assert objects_in(a.git_dir) <= stored + 1                           # only its commit
    assert objects_in(work / ".git") == project_objects                  # nothing written to the project
    (work / "f1.py").write_text("broken\n")
    b.undo()
    assert git(work, "status", "--porcelain") == status                  # the project's index is untouched
    assert (work / "f1.py").read_text() == "print(1)\n" * 50 and (work / "f0.py").read_text() == "changed\n"
    assert [e["label"] for e in a.entries()] == ["first"]                # each session keeps its own checkpoints


def test_a_session_from_before_the_shared_store_keeps_its_own(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "a.txt").write_text("a1")
    old = tmp_path / "old"
    (old / "snapshots.git").mkdir(parents=True)
    git(tmp_path, f"--git-dir={old / 'snapshots.git'}", "init", "-q")
    snaps = Snapshots(old, work)
    assert snaps.git_dir == old / "snapshots.git"
    assert snaps.checkpoint("old style")
    (work / "a.txt").write_text("a2")
    snaps.undo()
    assert (work / "a.txt").read_text() == "a1"


def turns(tmp_path, files):
    """A folder with *files*, and snapshots whose turns are run by turn(label, {path: text or None})."""
    work, sess = tmp_path / "work", tmp_path / "home" / "sessions" / "s1"
    work.mkdir()
    sess.mkdir(parents=True)
    for path, text in files.items():
        (work / path).parent.mkdir(parents=True, exist_ok=True)
        (work / path).write_text(text)
    snaps = Snapshots(sess, work)

    def turn(label, edits):
        commit = snaps.checkpoint(label)
        for path, text in edits.items():
            (work / path).unlink() if text is None else (work / path).write_text(text)
        snaps.finish(commit, snaps.diff(commit, max_chars=0)["to"])
        return commit
    return work, snaps, turn


LINES = "".join(f"line {i}\n" for i in range(1, 9))


@pytest.mark.parametrize("rollback_fails", [False, True])
def test_undo_checkout_failure_after_removal(tmp_path, monkeypatch, rollback_fails):
    work, snaps, turn = turns(tmp_path, {"a.txt": "old"})
    start = turn("edit", {"a.txt": "new", "new.txt": "valuable"})
    run = snaps._git

    def locked(*args, **kwargs):
        if args[0] == "checkout" and (args[1] == start or rollback_fails):
            assert not (work / "new.txt").exists()
            raise SnapshotError("unable to unlink a.txt")
        return run(*args, **kwargs)

    monkeypatch.setattr(snaps, "_git", locked)
    with pytest.raises(SnapshotError, match="unable to unlink a.txt") as error:
        snaps.undo(require_end=True)
    assert snaps.has_checkpoint(start)
    assert (work / "a.txt").read_text() == "new"
    monkeypatch.setattr(snaps, "_git", run)
    if rollback_fails:
        assert "partially" in str(error.value)
        assert str(snaps.git_dir) in str(error.value)
        before = re.search(r"[0-9a-f]{40,64}", str(error.value)).group()
        snaps.restore_paths(before, ["new.txt"])
    assert (work / "new.txt").read_text() == "valuable"
    snaps.undo(require_end=True)
    assert (work / "a.txt").read_text() == "old"
    assert not (work / "new.txt").exists()


def test_undo_second_remove_failure_restores_first_file(tmp_path, monkeypatch):
    work, snaps, turn = turns(tmp_path, {})
    start = turn("add", {"a": "first", "b": "second"})
    remove = snaps._remove

    def locked(path):
        if path == "b":
            raise PermissionError("locked b")
        remove(path)

    monkeypatch.setattr(snaps, "_remove", locked)
    with pytest.raises(SnapshotError, match="locked b"):
        snaps.undo(require_end=True)
    assert snaps.has_checkpoint(start)
    assert (work / "a").read_text() == "first"
    assert (work / "b").read_text() == "second"


@pytest.mark.parametrize("concurrent_edit", [False, True])
def test_undo_partial_checkout_preserves_other_edits(tmp_path, monkeypatch, concurrent_edit):
    work, snaps, turn = turns(tmp_path, {"a": "old", "b": "old"})
    start = turn("edit", {"a": "new", "b": "new", "removed": "valuable"})
    run = snaps._git

    def partial(*args, **kwargs):
        if args[:2] == ("checkout", start):
            run(*args[:4])
            assert (work / "a").read_text() == "old"
            (work / "unrelated").write_text("keep")
            if concurrent_edit:
                (work / "b").write_text("other editor")
            raise SnapshotError("locked b")
        return run(*args, **kwargs)

    monkeypatch.setattr(snaps, "_git", partial)
    with pytest.raises(SnapshotError, match="locked b") as error:
        snaps.undo(require_end=True)
    assert ("partially" in str(error.value)) == concurrent_edit
    assert snaps.has_checkpoint(start)
    assert (work / "removed").read_text() == "valuable"
    assert (work / "a").read_text() == "new"
    assert (work / "b").read_text() == ("other editor" if concurrent_edit else "new")
    assert (work / "unrelated").read_text() == "keep"


@pytest.mark.skipif(os.name != "nt", reason="Windows handle without delete sharing")
def test_undo_locked_file_on_windows(tmp_path):
    import ctypes
    from ctypes import wintypes

    work, snaps, turn = turns(tmp_path, {"a.txt": "old"})
    start = turn("edit", {"a.txt": "new", "new.txt": "valuable"})
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                   wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateFileW(str(work / "a.txt"), 0x80000000, 1, None, 3, 0, None)
    assert handle != wintypes.HANDLE(-1).value
    try:
        with pytest.raises(SnapshotError):
            snaps.undo(require_end=True)
    finally:
        kernel.CloseHandle(handle)
    assert snaps.has_checkpoint(start)
    assert (work / "a.txt").read_text() == "new"
    assert (work / "new.txt").read_text() == "valuable"


def test_a_checkpoint_dropped_by_undo_cannot_be_restored(tmp_path):
    work, snaps, turn = turns(tmp_path, {"a.txt": "a0\n"})
    c1 = turn("turn 1", {"a.txt": "a1\n"})
    snaps.undo()
    (work / "a.txt").write_text("later edit\n")
    with pytest.raises(SnapshotError, match="no longer in this session"):
        snaps.restore_to(c1)
    with pytest.raises(SnapshotError, match="no longer in this session"):
        snaps.preview_restore_to(c1)
    assert (work / "a.txt").read_text() == "later edit\n"


def test_rewind_takes_back_only_the_turns_lines_and_keeps_edits_made_between_them(tmp_path):
    work, snaps, turn = turns(tmp_path, {"a.txt": LINES, "b.txt": "b0\n"})
    c1 = turn("turn 1", {"a.txt": LINES.replace("line 1\n", "agent 1\n")})
    (work / "a.txt").write_text((work / "a.txt").read_text().replace("line 8\n", "mine 8\n"))
    turn("turn 2", {"b.txt": "b1\n"})
    (work / "a.txt").write_text((work / "a.txt").read_text().replace("line 5\n", "mine 5\n"))

    preview = {f["path"]: f for f in snaps.preview_restore_to(c1)}
    assert preview["a.txt"]["kept"] and not preview["a.txt"]["conflict"]
    assert (preview["a.txt"]["added"], preview["a.txt"]["deleted"]) == (1, 1)
    assert not preview["b.txt"]["kept"]
    snaps.restore_to(c1, require_end=True)
    assert (work / "a.txt").read_text() == LINES.replace("line 8", "mine 8").replace("line 5", "mine 5")
    assert (work / "b.txt").read_text() == "b0\n"
    assert snaps.entries() == [] and snaps.overwritten is None


def test_rewind_keeps_edits_to_other_files_when_the_turn_touched_a_name_git_reads_as_a_glob(tmp_path):
    # Why: a bare `git checkout -- *.txt` expands the pathspec and overwrites files the turn never touched.
    glob = "[b].txt" if os.name == "nt" else "*.txt"
    work, sess = tmp_path / "work", tmp_path / "home" / "sessions" / "s1"
    work.mkdir()
    (work / glob).write_text("star0\n")
    (work / "b.txt").write_text("b0\n")
    sess.mkdir(parents=True)
    snaps = Snapshots(sess, work)
    c1 = snaps.checkpoint("turn 1")
    (work / glob).write_text("star-agent\n")
    snaps.finish(c1, snaps.diff(c1, max_chars=0)["to"])
    (work / "b.txt").write_text("b-human\n")

    snaps.restore_to(c1, require_end=True)

    assert (work / glob).read_text() == "star0\n"
    assert (work / "b.txt").read_text() == "b-human\n"


def test_the_same_lines_changed_between_turns_stop_the_rewind_until_forced_and_can_be_put_back(tmp_path):
    work, snaps, turn = turns(tmp_path, {"a.txt": "a0\n", "b.txt": "b0\n", "notes.txt": "n0\n"})
    c1 = turn("turn 1", {"a.txt": "a1-agent\n"})
    (work / "a.txt").write_text("a1-human\n")
    (work / "notes.txt").write_text("n1-human\n")
    turn("turn 2", {"b.txt": "b1-agent\n"})

    assert {f["path"]: f["conflict"] for f in snaps.preview_restore_to(c1)} == {"a.txt": True, "b.txt": False}
    with pytest.raises(SnapshotConflict, match=r"a\.txt changed after the agent edited it") as stopped:
        snaps.restore_to(c1, require_end=True)
    assert stopped.value.paths == ["a.txt"]
    assert (work / "a.txt").read_text() == "a1-human\n" and (work / "b.txt").read_text() == "b1-agent\n"
    assert len(snaps.entries()) == 2

    snaps.restore_to(c1, require_end=True, force=True)
    assert [(work / p).read_text() for p in ("a.txt", "b.txt", "notes.txt")] == ["a0\n", "b0\n", "n1-human\n"]
    before, paths = snaps.overwritten
    assert paths == ["a.txt"]
    snaps.restore_paths(before, paths)
    assert (work / "a.txt").read_text() == "a1-human\n" and (work / "b.txt").read_text() == "b0\n"


@pytest.mark.parametrize("failure", ["write", "replace"])
def test_an_interrupted_index_write_keeps_the_previous_checkpoints(tmp_path, monkeypatch, failure):
    work, snaps, turn = turns(tmp_path, {"a.txt": "a0\n"})
    turn("turn 1", {"a.txt": "a1\n"})
    before = snaps.index.read_bytes()

    def partial_write(path, data, **kwargs):
        path.write_bytes(b"[")
        raise OSError("no space left on device")

    def failed_replace(src, dst):
        raise OSError("no space left on device")

    if failure == "write":
        monkeypatch.setattr(Path, "write_text", partial_write)
    else:
        monkeypatch.setattr("freehand.snapshots.os.replace", failed_replace)
    with pytest.raises(OSError, match="no space left on device"):
        snaps._save([])
    assert snaps.index.read_bytes() == before and len(snaps.entries()) == 1
    assert not list(snaps.index.parent.glob(".snapshots.json.*.tmp"))


def test_a_briefly_busy_windows_index_can_be_replaced_without_losing_checkpoints(tmp_path, monkeypatch):
    from freehand.runtime import osutil

    _, snaps, _ = turns(tmp_path, {"a.txt": "a0\n"})
    first = snaps.checkpoint("first")
    assert first
    original = snaps.index.read_bytes()
    replace = os.replace
    attempts = []

    def busy_once(source, target):
        if target == snaps.index:
            attempts.append(source)
            assert snaps.index.read_bytes() == original
            if len(attempts) == 1:
                raise PermissionError("index is busy")
        return replace(source, target)

    monkeypatch.setattr(osutil, "WINDOWS", True)
    monkeypatch.setattr(os, "replace", busy_once)
    second = snaps.checkpoint("second")
    assert second and [entry["commit"] for entry in snaps.entries()] == [first, second]
    assert len(attempts) == 2 and not list(snaps.index.parent.glob(".snapshots.json.*.tmp"))


def test_the_index_is_changed_while_the_snapshot_lock_is_held(tmp_path, monkeypatch):
    work, snaps, turn = turns(tmp_path, {"a.txt": "a0\n"})
    held = []
    real = Snapshots._save

    def spy(self, entries):
        held.append(self._held)
        return real(self, entries)
    monkeypatch.setattr(Snapshots, "_save", spy)
    commit = snaps.checkpoint("turn 1")
    snaps.finish(commit, snaps.diff(commit, max_chars=0)["to"])
    assert snaps.drop(commit) and not snaps.drop(commit)
    assert held and set(held) == {1}               # every read-modify-write ran inside _locked()


def test_undo_keeps_a_later_edit_elsewhere_in_the_file(tmp_path):
    work, snaps, turn = turns(tmp_path, {"a.txt": LINES})
    turn("turn 1", {"a.txt": LINES.replace("line 2\n", "agent 2\n")})
    (work / "a.txt").write_text((work / "a.txt").read_text().replace("line 7\n", "mine 7\n"))
    snaps.undo(require_end=True)
    assert (work / "a.txt").read_text() == LINES.replace("line 7", "mine 7")


def test_files_whose_lines_cannot_be_merged_are_conflicts(tmp_path):
    work, snaps, turn = turns(tmp_path, {"pic.bin": "\0one", "keep.txt": "k\n"})
    c1 = turn("turn 1", {"pic.bin": "\0two", "new.txt": "agent\n"})
    (work / "pic.bin").write_text("\0three")
    (work / "new.txt").write_text("agent\nmine\n")
    with pytest.raises(SnapshotConflict) as stopped:
        snaps.restore_to(c1, require_end=True)
    assert stopped.value.paths == ["new.txt", "pic.bin"]
    snaps.restore_to(c1, require_end=True, force=True)
    assert (work / "pic.bin").read_text() == "\0one" and not (work / "new.txt").exists()


def test_a_file_the_person_already_put_back_is_left_alone(tmp_path):
    work, snaps, turn = turns(tmp_path, {"a.txt": "a0\n"})
    c1 = turn("turn 1", {"a.txt": "a1\n"})
    (work / "a.txt").write_text("a0\n")
    assert snaps.preview_restore_to(c1) == []
    assert snaps.restore_to(c1, require_end=True) == []


@pytest.mark.parametrize('ending,keep', [(b'\n', False), (b'\r\n', True)])
def test_undo_preserves_line_endings_with_git_for_windows_defaults(tmp_path, monkeypatch, ending, keep):
    monkeypatch.setenv('HOME', str(tmp_path))
    (tmp_path / '.gitconfig').write_text('[core]\n\tautocrlf = true\n')
    work, sess = tmp_path / 'project', tmp_path / 'session'
    work.mkdir()
    sess.mkdir()
    file = work / 'notes.txt'
    original = ending.join([b'one', b'two', b'three', b'four', b'five', b'six', b''])
    file.write_bytes(original)
    snaps = Snapshots(sess, work)
    start = snaps.checkpoint('edit')
    file.write_bytes(original.replace(b'one', b'ONE'))
    snaps.finish(start, snaps.diff(start, max_chars=0)['to'])
    if keep:
        file.write_bytes(file.read_bytes().replace(b'six', b'SIX'))
    snaps.restore_to(start, require_end=True)
    assert file.read_bytes() == (original.replace(b'six', b'SIX') if keep else original)


def test_windows_roots_disable_undo():
    from pathlib import PureWindowsPath
    from freehand.snapshots import _at_root
    assert _at_root(PureWindowsPath('D:/'))
    assert _at_root(PureWindowsPath('//server/share/'))
    assert not _at_root(PureWindowsPath('D:/projects'))


def test_checkout_batches_are_planned_before_removing_files(tmp_path, monkeypatch):
    from freehand import gitpaths
    work, sess = tmp_path / 'project', tmp_path / 'session'
    work.mkdir()
    sess.mkdir()
    files = [work / ('demo ' + 'x' * 60 + str(n)) for n in range(12)]
    for f in files:
        f.write_bytes(b'old')
    snaps = Snapshots(sess, work)
    start = snaps.checkpoint('edit')
    for f in files:
        f.write_bytes(b'new')
    added = work / 'added'
    added.write_bytes(b'demo')
    snaps.finish(start, snaps.diff(start, max_chars=0)['to'])
    run = subprocess.run
    lengths = []

    def limit(argv, **kwargs):
        if 'checkout' in argv:
            lengths.append(len(subprocess.list2cmdline(argv).encode('utf-16-le')) // 2 + 1)
            assert lengths[-1] <= gitpaths.LIMIT
        return run(argv, **kwargs)

    monkeypatch.setattr(subprocess, 'run', limit)
    monkeypatch.setattr(gitpaths, 'LIMIT', 10)
    with pytest.raises(SnapshotError, match='too long'):
        snaps.restore(start)
    assert added.exists() and all(f.read_bytes() == b'new' for f in files)
    monkeypatch.setattr(gitpaths, 'LIMIT', 1000)
    snaps.restore_to(start, require_end=True)
    assert len(lengths) > 1 and not added.exists() and all(f.read_bytes() == b'old' for f in files)


def test_diff_counts_edits_without_hiding_line_endings_only_changes(tmp_path):
    work, sess = tmp_path / 'project', tmp_path / 'session'
    work.mkdir()
    sess.mkdir()
    file = work / 'notes.txt'
    file.write_bytes(b'old\r\nunchanged\r\n')
    snaps = Snapshots(sess, work)
    start = snaps.checkpoint('edit')
    file.write_bytes(b'new\nunchanged\n')
    result = snaps.diff(start)
    row, = result['files']
    assert (row['added'], row['deleted']) == (1, 1)
    assert ' unchanged\n' in result['patch'] and '-unchanged' not in result['patch']
    file.write_bytes(b'old\nunchanged\n')
    result = snaps.diff(start)
    assert result['files'][0]['path'] == 'notes.txt' and '-unchanged' in result['patch']
    snaps.undo()
    assert file.read_bytes() == b'old\r\nunchanged\r\n'


@pytest.mark.parametrize("terminal", [False, True])
def test_slow_checkpoint_does_not_hold_bash_or_publish_after_timeout(tmp_path, monkeypatch, terminal):
    import threading
    from freehand import control, snapshots

    monkeypatch.setattr(snapshots, "TOOL_WAIT_S", 2.0)

    work = tmp_path / "project"
    work.mkdir()
    blocked, release, returned = threading.Event(), threading.Event(), threading.Event()
    srv = FakeResponses([[call("bash", 1, command="echo first > first.txt")], [say("done")],
                         [call("bash", 2, command="echo second > second.txt")], [say("done")]])
    drv = None
    try:
        session.save_setting("api_base", srv.url)
        d = session.create(work, interactive=True)
        if terminal:
            drv = Driver(d, work)
        app = drv.app if drv else control.Controller(d, work)
        real = app.snaps._commit
        workers = []

        def slow(message, **kwargs):
            if message.startswith("before: first"):
                workers.append(threading.current_thread())
                blocked.set()
                release.wait(15)
                returned.set()
            return real(message, **kwargs)

        monkeypatch.setattr(app.snaps, "_commit", slow)
        try:
            if drv:
                drv.send("first task\r")
            else:
                app.send("first task")
            assert blocked.wait(5)
            wait_until(lambda: (work / "first.txt").exists(), timeout=6, what="Bash before the slow scan ends")
            wait_until(lambda: not app.busy, timeout=3, what="the turn to end without the scan")
            assert not returned.is_set()
            assert app.messages()[-1]["commit"] is None
            assert "cannot be undone" in (drv.out if drv else app.state()["undo_off"])
        finally:
            release.set()
            for worker in workers:
                worker.join(5)
        assert not app.snaps.entries()
        assert app.snaps.disabled
        if drv:
            drv.turn("second task")
        else:
            app.send("second task")
            app.worker.join(10)
        assert app.snaps.disabled is None
        assert len(app.snaps.entries()) == 1
        assert [r["text"] for r in app.messages()] == ["first task", "second task"]
        assert app.messages()[0]["commit"] is None
        app.snaps.undo(require_end=True)
        assert (work / "first.txt").exists() and not (work / "second.txt").exists()
    finally:
        if drv:
            drv.quit()
        srv.close()


def test_checkpoint_wait_budget_starts_at_first_command_and_is_not_renewed(monkeypatch):
    from types import SimpleNamespace
    from freehand import snapshots

    clock = [0.0]
    replies = []
    monkeypatch.setattr(snapshots, "TOOL_WAIT_S", 2.0)
    gate = snapshots.CheckpointGate(SimpleNamespace(), replies.append)
    monkeypatch.setattr(snapshots, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    clock[0] = 30.0  # A long model call does not spend the command's wait budget.
    assert not gate.wait(0)
    clock[0] += 1.99
    assert not gate.wait(0)
    clock[0] += 0.02
    assert gate.wait(0) and gate.wait(0)
    assert gate.expired and replies == [None]


def test_warm_index_is_shared_but_only_send_decides_what_undo_restores(tmp_path):
    from freehand import snapshots
    work = tmp_path / "work"
    work.mkdir()
    git(work, "init", "-q")
    session.set_trust(work, True)
    (work / "note").write_text("draft")
    (work / "local").write_text("before ignore")
    (work / "gone").write_text("gone")
    (work / "small").write_bytes(b"x" * (snapshots.MAX_FILE_BYTES + 1))
    (work / "large").write_text("temporary")
    git(work, "add", "note")
    original = (work / ".git/index").read_bytes()
    d = tmp_path / "session"
    d.mkdir()
    snaps = Snapshots(d, work)
    first = snapshots.warm_async(work)
    second = snapshots.warm_async(work)
    for worker in (first, second):
        worker.join(10)
        assert not worker.is_alive()
    assert (snaps.git_dir / "warm-index").exists()
    assert not snaps.index.exists() and not (snaps.git_dir / "index").exists()
    assert not snaps._git("rev-parse", "--verify", "-q", "HEAD", check=False)
    assert (work / ".git/index").read_bytes() == original
    (work / "small").write_text("now small")
    (work / "large").write_bytes(b"x" * (snapshots.MAX_FILE_BYTES + 1))
    (work / "note").write_text("typed before sending")
    (work / "gone").unlink()
    (work / "extra").write_text("new")
    (work / ".gitignore").write_text("local\n")
    commit = snaps.checkpoint("first turn")
    assert commit and len(snaps.entries()) == 1
    assert not (snaps.git_dir / "warm-index").exists()
    paths = snaps._git("ls-tree", "-r", "--name-only", commit).splitlines()
    assert set(paths) == {"note", "extra", ".gitignore", "small"}
    (work / "note").write_text("model edit")
    (work / "local").write_text("ignored")
    snaps.undo()
    assert (work / "note").read_text() == "typed before sending"
    assert (work / "local").read_text() == "ignored" and not (work / "gone").exists()
    snapshots.warm_async(work).join(10)
    assert not (snaps.git_dir / "warm-index").exists()
    assert (work / ".git/index").read_bytes() == original


def test_warmup_requires_trust_and_skips_folders_containing_private_state(tmp_path):
    from freehand import snapshots
    work = tmp_path / "project"
    work.mkdir()
    for folder, trusted in [(work, None), (work, False), (tmp_path, True)]:
        if trusted is not None:
            session.set_trust(folder, trusted)
        snapshots.warm_async(folder).join(10)
        assert not snapshots.store_for(folder).exists()


def test_new_terminal_session_warms_before_the_first_message(tmp_path):
    work = tmp_path / "project"
    work.mkdir()
    session.set_trust(work, True)
    (work / "draft").write_text("text")
    session.save_setting("api_base", "http://127.0.0.1:1")
    d = session.create(work, interactive=True)
    drv = Driver(d, work)
    try:
        wait_until(lambda: (drv.app.snaps.git_dir / "warm-index").is_file(), what="preparing the project")
        assert not drv.app.snaps.entries() and not drv.app.messages()
    finally:
        drv.quit()


@pytest.mark.parametrize("windows, limit", [(True, 5.0), (False, 2.0)])
def test_a_first_command_waits_longer_for_the_snapshot_on_windows(monkeypatch, windows, limit):
    from types import SimpleNamespace
    from freehand import snapshots
    monkeypatch.setattr(snapshots, "TOOL_WAIT_S", snapshots.TOOL_WAIT_BY_SYSTEM[windows])
    now = [100.0]
    monkeypatch.setattr(snapshots, "time", SimpleNamespace(monotonic=lambda: now[0]))
    snaps, replies = SimpleNamespace(disabled=""), []
    gate = snapshots.CheckpointGate(snaps, replies.append)
    assert gate.wait(0) is False                           # the first command asks: the wait starts here
    now[0] += limit - 0.1
    assert gate.wait(0) is False and not gate.expired and not snaps.disabled
    now[0] += 0.2
    assert gate.wait(0) is True and gate.expired and replies == [None]
    assert snaps.disabled == snapshots.SKIPPED


def test_late_warmup_does_not_publish_or_rewind_a_timed_out_turn(tmp_path, monkeypatch):
    import threading
    from freehand import snapshots

    monkeypatch.setattr(snapshots, "TOOL_WAIT_S", 2.0)
    work = tmp_path / "project"
    work.mkdir()
    session.set_trust(work, True)
    snaps = Snapshots(session.create(work, interactive=True), work)
    started, release, done = threading.Event(), threading.Event(), threading.Event()
    entered = threading.Event()
    stage = snapshots._Store._stage
    checkpoint = snaps.checkpoint

    def pause(self, *, warm=False):
        if warm:
            started.set()
            release.wait(10)
        return stage(self, warm=warm)

    def record(label):
        entered.set()
        try:
            return checkpoint(label)
        finally:
            done.set()

    monkeypatch.setattr(snapshots._Store, "_stage", pause)
    monkeypatch.setattr(snaps, "checkpoint", record)
    worker = snapshots.warm_async(work)
    replies = []
    try:
        assert started.wait(5)
        other = snapshots.warm_async(work)
        other.join(3)
        assert not other.is_alive()  # A second window never queues another scan behind this one.
        gate = snaps.checkpoint_async("first", replies.append)
        assert entered.wait(5)
        # polled as the agent does: one wait can end a moment before the deadline, which only means "not yet"
        wait_until(lambda: gate.wait(0.2), timeout=5, what="the gate to give up on the snapshot")
        assert gate.expired and replies == [None]
        (work / "first").write_text("keep")
    finally:
        release.set()
        worker.join(10)
    assert done.wait(5) and not snaps.entries()
    assert checkpoint("second")
    (work / "second").write_text("remove")
    snaps.undo()
    assert (work / "first").read_text() == "keep" and not (work / "second").exists()


def test_damaged_warm_index_falls_back_to_a_normal_checkpoint(tmp_path):
    from freehand import snapshots
    work = tmp_path / "project"
    work.mkdir()
    session.set_trust(work, True)
    snaps = Snapshots(session.create(work, interactive=True), work)
    snapshots.warm_async(work).join(10)
    (snaps.git_dir / "warm-index").write_bytes(b"incomplete")
    (work / "note").write_text("keep")
    assert snaps.checkpoint("first")
    (work / "note").write_text("edit")
    snaps.undo()
    assert (work / "note").read_text() == "keep"


def test_warm_checkpoint_refreshes_new_and_edited_files_in_one_scan(tmp_path, monkeypatch):
    from freehand import snapshots
    work = tmp_path / "project"
    work.mkdir()
    session.set_trust(work, True)
    snaps = Snapshots(session.create(work, interactive=True), work)
    (work / "draft").write_text("old")
    snapshots.warm_async(work).join(10)
    assert (snaps.git_dir / "warm-index").is_file()
    (work / "draft").write_text("edited before sending")
    (work / "new").write_text("added before sending")
    calls = []
    run = snaps._git

    def track(*args, **kwargs):
        calls.append(args[0])
        return run(*args, **kwargs)

    monkeypatch.setattr(snaps, "_git", track)
    commit = snaps.checkpoint("first")
    assert commit and run("show", f"{commit}:draft") == "edited before sending"
    assert run("show", f"{commit}:new") == "added before sending"
    assert calls.count("ls-files") <= 2  # One scan for new and changed files, one for newly ignored paths.
    assert "update-index" not in calls


@pytest.mark.parametrize("path, ignore", [("foo/notes.txt", ""), ("foo/build.log", "*.log\n"), ("foo", "foo\n")])
def test_undo_does_not_delete_what_now_sits_where_a_deleted_file_was(tmp_path, path, ignore):
    work, snaps, turn = turns(tmp_path, {"foo": "original\n"})
    c1 = turn("turn 1", {"foo": None})
    if ignore:
        (work / ".gitignore").write_text(ignore)
    (work / path).parent.mkdir(exist_ok=True)
    (work / path).write_text("mine\n")
    for force in (False, True):                 # an overwrite could not give these back, so it is not one to force
        with pytest.raises(SnapshotBlocked) as stopped:
            snaps.restore_to(c1, require_end=True, force=force)
        assert stopped.value.paths == ["foo"] and "Move it somewhere else" in str(stopped.value)
        assert (work / path).read_text() == "mine\n" and snaps.overwritten is None
    (work / "foo").rename(work / "aside")       # out of the way, as the message asks: the file comes back
    snaps.restore_to(c1, require_end=True)
    assert (work / "foo").read_text() == "original\n"
    assert (work / "aside" / Path(path).relative_to("foo")).read_text() == "mine\n"


def test_undo_in_the_repl_does_not_offer_to_overwrite_a_folder_where_a_deleted_file_was(tmp_path):
    work = tmp_path / "project"
    work.mkdir()
    (work / "foo").write_text("original\n")
    srv = FakeResponses([[call("bash", 1, command="rm foo")], [say("Done.")]])
    try:
        session.save_setting("api_base", srv.url)
        drv = Driver(session.create(work, interactive=True), work)
        drv.turn("remove the file")
        (work / "foo").mkdir()
        (work / "foo" / "notes.txt").write_text("mine\n")
        drv.send("/undo\r")
        wait_until(lambda: "Restore the files" in drv.out, what="the undo question")
        time.sleep(0.3)
        drv.send("\x1b[B\r")
        wait_until(lambda: "foo is in the way of a file the agent removed" in drv.out, what="what is in the way")
        assert "Move it somewhere else, then try again." in drv.out and "Overwrite those changes" not in drv.out
        drv.quit()
    finally:
        srv.close()
    assert (work / "foo" / "notes.txt").read_text() == "mine\n"


def test_undo_failing_to_clear_folder_restores_its_files(tmp_path, monkeypatch):
    work, snaps, _ = turns(tmp_path, {"foo": "original"})
    start = snaps.checkpoint("replace file with folder")
    folder = work / "foo"
    folder.unlink()
    folder.mkdir()
    (folder / "a").write_text("valuable")
    (folder / "b").write_text("locked")
    snaps.finish(start, snaps.diff(start, max_chars=0)["to"])

    def fail(path):
        assert path == "foo"
        (folder / "a").unlink(missing_ok=True)
        raise PermissionError("cannot clear folder")

    monkeypatch.setattr(snaps, "_clear_dir", fail)
    with pytest.raises(SnapshotError, match="cannot clear folder"):
        snaps.undo(require_end=True)
    assert snaps.has_checkpoint(start)
    assert (folder / "a").read_text() == "valuable"
    assert (folder / "b").read_text() == "locked"


def test_undo_of_a_file_turned_into_a_folder_is_not_a_conflict(tmp_path):
    work, snaps, turn = turns(tmp_path, {"foo": "original\n"})
    commit = snaps.checkpoint("turn 1")
    (work / "foo").unlink()
    (work / "foo").mkdir()
    (work / "foo" / "a.txt").write_text("agent\n")
    snaps.finish(commit, snaps.diff(commit, max_chars=0)["to"])
    snaps.restore_to(commit, require_end=True)
    assert (work / "foo").read_text() == "original\n"


def test_undo_does_not_delete_an_empty_folder_where_a_deleted_file_was(tmp_path):
    work, snaps, turn = turns(tmp_path, {"foo": "original\n"})
    c1 = turn("turn 1", {"foo": None})
    (work / "foo").mkdir()
    with pytest.raises(SnapshotConflict) as stopped:
        snaps.restore_to(c1, require_end=True)
    assert stopped.value.paths == ["foo"]
    assert (work / "foo").is_dir()
    snaps.restore_to(c1, require_end=True, force=True)
    assert (work / "foo").read_text() == "original\n"


@pytest.mark.parametrize("rules", ["*.log\n", None])
def test_undo_keeps_files_that_were_ignored_when_the_turn_started(tmp_path, rules):
    work, snaps, turn = turns(tmp_path, {".gitignore": ".env\nnotes/\n", ".env": "KEY=1\n", "notes/todo.md": "mine\n"})
    c1 = turn("change the rules", {".gitignore": rules, "new.txt": "agent\n"})
    assert snaps.changes_since(c1) == [("M" if rules else "D", ".gitignore"), ("A", "new.txt")]
    assert [f["path"] for f in snaps.preview_restore_to(c1)] == [".gitignore", "new.txt"]
    snaps.undo(require_end=True)
    assert (work / ".gitignore").read_text() == ".env\nnotes/\n" and not (work / "new.txt").exists()
    assert (work / ".env").read_text() == "KEY=1\n" and (work / "notes" / "todo.md").read_text() == "mine\n"


def test_going_back_several_turns_restores_a_formerly_ignored_file_as_far_as_it_is_known(tmp_path):
    work, snaps, turn = turns(tmp_path, {".gitignore": ".env\n", ".env": "KEY=1\n"})
    c1 = turn("change the rules", {".gitignore": "*.log\n"})
    turn("remove it", {".env": None})
    snaps.restore_to(c1, require_end=True)
    assert (work / ".gitignore").read_text() == ".env\n" and (work / ".env").read_text() == "KEY=1\n"


def test_undo_without_a_recorded_turn_end_and_a_single_file_revert_keep_formerly_ignored_files(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (tmp_path / "session").mkdir()
    snaps = Snapshots(tmp_path / "session", work)
    (work / ".gitignore").write_text(".env\n")
    (work / ".env").write_text("KEY=1\n")
    commit = snaps.checkpoint("change the rules")
    (work / ".gitignore").write_text("")
    snaps.restore_paths(commit, [".env"])
    assert (work / ".env").read_text() == "KEY=1\n"
    snaps.undo()
    assert (work / ".gitignore").read_text() == ".env\n" and (work / ".env").read_text() == "KEY=1\n"


def test_undo_still_removes_new_files_beside_ignored_ones(tmp_path):
    work, snaps, turn = turns(tmp_path, {".gitignore": "*.log\n", "logs/old.log": "mine\n"})
    turn("add files", {".gitignore": "", "logs/new.txt": "agent\n", "logs/new.log": "agent\n"})
    snaps.undo(require_end=True)
    assert [p.name for p in (work / "logs").iterdir()] == ["old.log"]
    assert (work / "logs" / "old.log").read_text() == "mine\n"


def test_undo_keeps_the_files_of_a_repository_without_a_commit_whose_git_folder_was_removed(tmp_path):
    work, snaps, turn = turns(tmp_path, {"a.txt": "a\n", "inner/work.py": "mine\n"})
    git(work / "inner", "init", "-q")
    commit = snaps.checkpoint("remove .git")
    (work / "inner" / ".git").rename(tmp_path / "removed")
    snaps.finish(commit, snaps._commit("end"))
    snaps.undo(require_end=True)
    assert (work / "inner" / "work.py").read_text() == "mine\n"


def test_interactive_undo_reports_snapshot_error_from_changes_since_without_dropping_checkpoint():
    from freehand.ui import Interactive

    class BrokenSnapshots:
        disabled = None
        overwritten = None

        def __init__(self):
            self.dropped = []

        def entries(self):
            return [{"commit": "deadbeef", "label": "last turn"}]

        def changes_since(self, commit):
            raise SnapshotError("bad object deadbeef")

        def drop(self, commit):
            self.dropped.append(commit)

    said = []
    ui = object.__new__(Interactive)
    ui._wait_snapshot = lambda: None
    ui.snaps = BrokenSnapshots()
    ui.say = lambda msg, style="": said.append((msg, style))

    ui.undo()

    assert said == [("The files could not be checked: bad object deadbeef", "err")]
    assert ui.snaps.dropped == []


def test_file_texts_reads_added_modified_deleted_and_respects_bounds(tmp_path):
    from freehand.snapshots import SnapshotError
    work = tmp_path / "work"
    work.mkdir()
    (tmp_path / "session").mkdir()
    snaps = Snapshots(tmp_path / "session", work)
    with pytest.raises(SnapshotError):
        snaps.file_texts("HEAD", "HEAD", ["a.txt"])
    assert not (snaps.git_dir / "HEAD").exists()

    (work / "mod.txt").write_text("before\n")
    (work / "del.txt").write_text("gone\n")
    (work / "big.txt").write_text("a" * 50)
    (work / "badutf8.txt").write_bytes(b"ok\n")
    c1 = snaps.checkpoint("turn 1")
    assert c1 is not None

    (work / "mod.txt").write_text("after\n")
    (work / "del.txt").unlink()
    (work / "add.txt").write_text("created\n")
    (work / "bin.dat").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x01")
    (work / "big.txt").write_text("b" * 200)
    (work / "badutf8.txt").write_bytes(b"\xff\xfe\xfd")
    (work / "extra1.txt").write_text("1" * 30)
    (work / "extra2.txt").write_text("2" * 30)
    diff = snaps.diff(c1, max_chars=0)
    c2 = diff["to"]

    texts = snaps.file_texts(
        c1, c2,
        ["add.txt", "mod.txt", "del.txt", "bin.dat", "big.txt", "badutf8.txt", "missing.txt"],
        max_file_bytes=100, max_total_bytes=500, max_files=10,
    )
    assert texts == {
        "add.txt": (None, "created\n"),
        "mod.txt": ("before\n", "after\n"),
        "del.txt": ("gone\n", ""),
    }

    # Total byte budget skips files that would push over max_total_bytes while still fitting smaller ones.
    bounded_total = snaps.file_texts(
        c1, c2, ["extra1.txt", "extra2.txt", "add.txt"], max_file_bytes=100, max_total_bytes=40, max_files=10,
    )
    assert bounded_total == {"extra1.txt": (None, "1" * 30), "add.txt": (None, "created\n")}

    # File count cap stops once max_files diffs have been collected.
    bounded_count = snaps.file_texts(c1, c2, ["add.txt", "mod.txt", "del.txt"], max_files=2)
    assert list(bounded_count) == ["add.txt", "mod.txt"]

    with pytest.raises(SnapshotError):
        snaps.file_texts("deadbeef" * 5, c2, ["add.txt"])
