"""Per-turn snapshots and /undo."""
from __future__ import annotations

import re

import subprocess
import time
from pathlib import Path

import pytest
from fakes import FakeResponses, call, developer_texts, say
from repl_driver import Driver, wait_until
from freehand import session
from freehand.snapshots import SnapshotConflict, Snapshots, ignores_case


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
    (work / "docs" / "说明.md").write_text("这个文件\n")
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
    for k in range(20):
        (work / f"f{k}.py").write_text(f"print({k})\n" * 50)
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
    work, sess = tmp_path / "work", tmp_path / "home" / "sessions" / "s1"
    work.mkdir()
    (work / "sub").mkdir()
    (work / "*.txt").write_text("star0\n")
    (work / "sub" / "b.txt").write_text("b0\n")
    sess.mkdir(parents=True)
    snaps = Snapshots(sess, work)
    c1 = snaps.checkpoint("turn 1")
    (work / "*.txt").write_text("star-agent\n")
    snaps.finish(c1, snaps.diff(c1, max_chars=0)["to"])
    (work / "sub" / "b.txt").write_text("b-human\n")

    snaps.restore_to(c1, require_end=True)

    assert (work / "*.txt").read_text() == "star0\n"
    assert (work / "sub" / "b.txt").read_text() == "b-human\n"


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
