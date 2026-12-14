"""Per-turn snapshots of the working directory, for /undo.

Every folder worked in has one private git repository under ~/.freehand/snapshots/, shared by all its sessions: its
work tree is the folder, and before every turn the current files are committed there; /undo compares that
checkpoint with the files now and restores what the turn changed. A session only keeps the list of its own
checkpoints (snapshots.json), so a second session in a folder adds what changed, not another copy of everything.
In a git repository the private one borrows the project's object store (objects/info/alternates): files the project
has committed are already there and are not stored again. Nothing is ever written
to the project's own repository, index or branches. Files the project's .gitignore excludes are not snapshotted (and
so not restored). Sessions from before this keep their own <session>/snapshots.git.
"""
from __future__ import annotations

import contextlib
import difflib
import hashlib
import itertools
import json
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path, PurePath
from typing import Any

from freehand import gitpaths, safepath, session
from freehand.runtime import osutil

TIMEOUT_S = 30
# How long a first command waits for the files' snapshot before it runs without one. Starting git and walking a
# folder take longer on Windows: with two seconds a folder of a few files sometimes got no snapshot there.
TOOL_WAIT_BY_SYSTEM = {True: 5.0, False: 2.0}            # keyed by "is this Windows"
TOOL_WAIT_S = TOOL_WAIT_BY_SYSTEM[osutil.WINDOWS]
SKIPPED = "File snapshot timed out. File changes from this turn cannot be undone."
# Left out of snapshots: a file larger than this (data, media, archives: rarely what a turn edits, and copying them
# into every session cost seconds before the first model call and hundreds of megabytes per session), and what
# can be made again. A file once left out stays out for the session, so undo never mistakes it for a new file.
MAX_FILE_BYTES = 1024 * 1024
ALWAYS_LEFT_OUT = ["node_modules/", ".venv/", "venv/", "__pycache__/", "*.pyc", ".mypy_cache/", ".pytest_cache/",
                   ".ruff_cache/", ".tox/", ".DS_Store"]
# The project's own .git/config is read by rev-parse here, and core.fsmonitor there would run a command it names.
GIT = ("git", "-c", "core.fsmonitor=false", "-c", "core.quotePath=false")   # paths as they are: 说明.md, not "\350…"
IDENTITY = ["-c", "user.name=freehand", "-c", "user.email=freehand@localhost", "-c", "commit.gpgsign=false"]


class SnapshotError(Exception):
    pass


class SnapshotTimeout(SnapshotError):
    pass


class SnapshotConflict(SnapshotError):
    """Someone changed the same lines a turn changed. Nothing was restored; force=True overwrites *paths*."""

    def __init__(self, paths: list[str]) -> None:
        self.paths = paths
        shown = ", ".join(paths[:10]) + (f" and {len(paths) - 10} more" if len(paths) > 10 else "")
        super().__init__(f"{shown} changed after the agent edited {'them' if len(paths) > 1 else 'it'}, in the same "
                         "places. Nothing was restored, so those changes are kept.")


class SnapshotBlocked(SnapshotError):
    """Files that could not be put back afterwards sit where a file is to return. Nothing was restored, forced or
    not: the person moves *paths* away first."""

    def __init__(self, paths: list[str]) -> None:
        self.paths = paths
        shown = ", ".join(paths[:10]) + (f" and {len(paths) - 10} more" if len(paths) > 10 else "")
        many = len(paths) > 1
        super().__init__(f"{shown} {'are' if many else 'is'} in the way of {'files' if many else 'a file'} the agent "
                         f"removed, and {'hold' if many else 'holds'} files that could not be put back afterwards. "
                         f"Nothing was restored. Move {'them' if many else 'it'} somewhere else, then try again.")


def store_for(workdir: Path) -> Path:
    """The folder's snapshot repository, shared by every session that works in it."""
    try:
        from freehand.runtime.auth import home
        root = home()
    except ImportError:                              # pragma: no cover  (the runtime copied without its package)
        root = Path.home() / ".freehand"
    key = hashlib.sha256(str(workdir.resolve()).encode("utf-8")).hexdigest()[:16]
    return root / "snapshots" / f"{workdir.resolve().name or 'root'}-{key}"


def ignores_case(folder: Path) -> bool:
    """Whether names in *folder* ignore case, as on a Windows drive in WSL. An entry with a letter in its name tells
    (the same file under the name with its case swapped); the folder's own name speaks for its parent, as a fallback."""
    try:
        entries = list(itertools.islice(folder.iterdir(), 200))
    except OSError:
        return False
    for path in [*entries, folder]:
        swapped = path.name.swapcase()
        if swapped == path.name:
            continue
        try:
            own = os.lstat(path)
        except OSError:
            continue
        try:
            other = os.lstat(path.with_name(swapped))
        except OSError:
            return False
        return (own.st_dev, own.st_ino) == (other.st_dev, other.st_ino)
    return False


def _at_root(folder: PurePath) -> bool:
    return folder.is_absolute() and folder.parent == folder


class CheckpointGate:
    """The worker starts with the model. Only the first command starts the extra wait budget."""

    def __init__(self, snapshots: Snapshots, then: Any) -> None:
        self.snapshots = snapshots
        self.then = then
        self.done = threading.Event()
        self.lock = threading.Lock()
        self.deadline: float | None = None
        self.expired = False
        self.recorded = False

    def wait(self, timeout: float) -> bool:
        # The agent polls so Stop still works. Parallel calls and repeated polls share one deadline.
        with self.lock:
            if self.deadline is None:
                self.deadline = time.monotonic() + TOOL_WAIT_S
            deadline = self.deadline
        if self.done.wait(min(timeout, max(0, deadline - time.monotonic()))):
            return True
        if time.monotonic() < deadline:
            return False
        with self.lock:
            if not self.recorded:
                self.expired = True
                self.snapshots.disabled = SKIPPED
                self.finish(None)
        return True

    def finish(self, commit: str | None) -> None:
        self.recorded = True
        try:
            self.then(commit)
        finally:
            if self.expired:  # A timed-out command must not wait for the worker to unwind.
                self.done.set()


def warm_async(workdir: Path) -> threading.Thread:
    """Prepare only a cold shared store. Opening a project must not create a session or an undo point."""
    def run() -> None:
        try:
            store = _Store(workdir, store_for(workdir))
            # Never scan Freehand's private state, even when a parent of FREEHAND_HOME is trusted.
            home = store.git_dir.parent.parent.resolve()
            if store.disabled or not osutil.can_lock():
                return
            if home.is_relative_to(workdir.resolve()) or workdir.resolve().is_relative_to(home):
                return
            if (store.git_dir / "HEAD").exists() or session.trust(workdir) is not True:
                return
            with store._locked(blocking=False):
                # A terminal, another tab or the actual first turn may already have started the scan.
                if not (store.git_dir / "HEAD").exists():
                    store._stage(warm=True)
        except (OSError, SnapshotError, session.SettingsError):
            pass  # Optional: the first turn always makes its own attempt.

    thread = threading.Thread(target=run, name="freehand-snapshot-warm", daemon=True)
    thread.start()
    return thread


class _Store:
    def __init__(self, workdir: Path, git_dir: Path) -> None:
        self.git_dir = git_dir
        self.workdir = workdir
        self.disabled: str | None = None
        self._permanent_disabled = False
        self._worker = threading.local()
        self.lock = threading.RLock()                # a diff asked for from another thread while a turn checkpoints
        self._held = 0                               # how deep this process is inside the file lock
        self._flocked = False
        self._ignore_case: bool | None = None
        home = Path.home().resolve()
        if workdir.resolve() == home or _at_root(workdir.resolve()):
            self.disabled = f"undo is off when working directly in {workdir}"
            self._permanent_disabled = True

    def _clear_stale_index_lock(self) -> None:
        try:
            (self.git_dir / "index.lock").unlink(missing_ok=True)
        except OSError:
            pass

    @contextlib.contextmanager
    def _locked(self, *, blocking: bool = True) -> Any:
        """One git at a time in the repository: across threads (the lock) and across processes (a file lock, as the
        terminal and the browser may work in the same folder at once)."""
        with self.lock:
            if self._held:
                self._held += 1
                try:
                    yield
                finally:
                    self._held -= 1
                return
            self.git_dir.mkdir(parents=True, exist_ok=True)
            with open(self.git_dir / "freehand.lock", "a+") as f:
                flocked = False
                try:
                    if osutil.can_lock():
                        osutil.lock(f, blocking=blocking)
                        flocked = True
                except OSError:   # pragma: no cover  (no file lock: the thread lock still holds)
                    if not blocking:
                        raise
                self._held = 1
                self._flocked = flocked
                try:
                    if flocked:
                        self._clear_stale_index_lock()
                    yield
                finally:
                    self._held = 0
                    self._flocked = False

    def _command(self, *args: str) -> list[str]:
        # The repository sits on FREEHAND_HOME's file system. Where the work tree's ignores case and that one does
        # not (a Windows drive in WSL), git must compare names as the work tree does: otherwise a case-only rename
        # looks like a new file beside the old one, and undo deletes the only copy. Given on every call, so
        # repositories made before this are covered too.
        if self._ignore_case is None:
            self._ignore_case = ignores_case(self.workdir)
        case = ["-c", "core.ignorecase=true"] if self._ignore_case else []
        # Snapshot blobs must keep the original bytes, not Git for Windows' global checkout preferences.
        return [*GIT, *case, "-c", "core.autocrlf=false", f"--git-dir={self.git_dir}",
                f"--work-tree={self.workdir}", *IDENTITY, *args]

    def _batches(self, command: list[str], paths: list[str]) -> list[list[str]]:
        try:
            return [command + group for group in gitpaths.batches(self._command(*command), paths)]
        except gitpaths.TooLong as exc:
            raise SnapshotError(str(exc)) from None

    def _checkout_plan(self, sources: dict[str, list[str]]) -> list[list[str]]:
        # Validate every batch before the first deletion, including the longer :(literal) form.
        plan = []
        for source, paths in sources.items():
            plan.extend(self._batches(["checkout", source, "--"], [f":(literal){p}" for p in paths]))
        return plan

    def _check_expired(self) -> None:
        gate = getattr(self._worker, "gate", None)
        if gate and gate.expired:
            raise SnapshotTimeout(SKIPPED)

    def _git(self, *args: str, check: bool = True, warm: bool = False) -> str:
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        if warm:
            env["GIT_INDEX_FILE"] = str(self.git_dir.resolve() / "warm-index")
        with self._locked():
            self._check_expired()
            try:
                out = subprocess.run(
                    self._command(*args),
                    cwd=self.workdir, capture_output=True, encoding="utf-8", errors="replace", timeout=TIMEOUT_S,
                    env=env)
            except FileNotFoundError:
                self._permanent_disabled = True
                raise SnapshotError("git is not installed") from None
            except subprocess.TimeoutExpired:
                if self._flocked:
                    self._clear_stale_index_lock()
                raise SnapshotTimeout(f"snapshot took longer than {TIMEOUT_S}s (too many files?)") from None
        if check and out.returncode != 0:
            raise SnapshotError((out.stderr or out.stdout).strip()[:500])
        return out.stdout

    def _stage(self, *, warm: bool = False) -> None:
        if not (self.git_dir / "HEAD").exists():
            self._git("init", "-q")
            (self.git_dir / "info").mkdir(exist_ok=True)
            with open(self.git_dir / "info" / "exclude", "a", encoding="utf-8", newline="\n") as f:
                f.write("\n".join(ALWAYS_LEFT_OUT) + "\n")
            (self.git_dir / "workdir").write_text(str(self.workdir.resolve()) + "\n", encoding="utf-8")
            self._borrow_objects()
        pending = None
        if not warm and (self.git_dir / "warm-index").is_file():
            pending = self._reuse_index()
        skip = self._skipped_paths(warm, pending)
        self._git("add", "-A", "--", ".", *(f":(exclude,literal){p.rstrip('/')}" for p in skip), warm=warm)

    def _reuse_index(self) -> str | None:
        # Git add refreshes edited files itself. Only newly ignored or oversized files must leave the index.
        cached = self.git_dir / "warm-index"
        try:
            pending = self._git("ls-files", "--modified", "--others", "--exclude-standard", "-z", warm=True)
            ignored = self._git("ls-files", "--cached", "--ignored", "--exclude-standard", "-z", warm=True)
            if ignored:
                for batch in self._batches(["update-index", "--force-remove", "--"], ignored.split("\0")[:-1]):
                    self._git(*batch, warm=True)
            cached.replace(self.git_dir / "index")
            return pending
        except (SnapshotError, OSError):
            cached.unlink(missing_ok=True)
            self._check_expired()
            return None

    def _borrow_objects(self) -> None:
        """In a git repository: read the project's objects instead of storing a copy (never written to)."""
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        try:
            out = subprocess.run([*GIT, "rev-parse", "--git-common-dir"], cwd=self.workdir, capture_output=True,
                                 text=True, encoding="utf-8", timeout=TIMEOUT_S, env=env)
        except (OSError, subprocess.SubprocessError):
            return
        common = out.stdout.strip() if out.returncode == 0 else ""
        objects = (self.workdir / common).resolve() / "objects" if common else None
        if objects and objects.is_dir() and objects.resolve() != (self.git_dir / "objects").resolve():
            (self.git_dir / "objects" / "info").mkdir(parents=True, exist_ok=True)
            # Git reads this file as bytes: the "\r" a text file gets on Windows would be part of the path.
            (self.git_dir / "objects" / "info" / "alternates").write_text(str(objects) + "\n", encoding="utf-8",
                                                                          newline="\n")

    def _has_commit(self, path: str) -> bool:
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        try:
            return subprocess.run([*GIT, "rev-parse", "--verify", "-q", "HEAD"], cwd=self.workdir / path,
                                  capture_output=True, timeout=TIMEOUT_S, env=env).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def _skipped_paths(self, warm: bool, pending: str | None) -> list[str]:
        """Only a real turn may permanently exclude a large file; it might shrink before the first send."""
        big, nested = [], []
        files = pending if pending is not None else self._git("ls-files", "--others", "--exclude-standard", "-z")
        for path in files.split("\0"):
            self._check_expired()
            if path.endswith("/"):
                nested.append(path)
                continue
            try:
                if path and (self.workdir / path).stat().st_size > MAX_FILE_BYTES:
                    big.append(path)
            except OSError:
                continue
        self._check_expired()
        # An unborn nested repository cannot be a gitlink. Skip it only until it has a commit.
        unborn = [p for p in nested if not self._has_commit(p)]
        if warm:
            return unborn + big
        if big:
            if pending is not None:
                # A file staged during warm-up may have grown past the limit while the user was typing.
                for batch in self._batches(["update-index", "--force-remove", "--"], big):
                    self._git(*batch)
            with open(self.git_dir / "info" / "exclude", "a", encoding="utf-8", newline="\n") as f:
                f.write("".join("/" + _literal(p) + "\n" for p in big))
        self.left_out = getattr(self, "left_out", 0) + len(big)
        return unborn


class Snapshots(_Store):
    def __init__(self, session_dir: Path, workdir: Path) -> None:
        own = session_dir / "snapshots.git"          # a session from before the shared store keeps its own
        super().__init__(workdir, own if (own / "HEAD").exists() else store_for(workdir))
        self.index = session_dir / "snapshots.json"
        self._consecutive_timeouts = 0
        self.overwritten: tuple[str, list[str]] | None = None   # (commit of the files before, paths) after force

    def entries(self) -> list[dict[str, Any]]:
        try:
            return json.loads(osutil.read_text(self.index))
        except (FileNotFoundError, ValueError):
            return []

    def has_checkpoint(self, commit: str) -> bool:
        """Whether *commit* is still one of this session's checkpoints (an undo drops it)."""
        return any(entry.get("commit") == commit for entry in self.entries())

    # The message record can outlive the checkpoint after an undo. Treating an unknown commit as "restore
    # everything since it" would bypass the conflict check and overwrite later edits.
    def _checkpoint_index(self, commit: str, entries: list[dict[str, Any]]) -> int:
        at = next((i for i, entry in enumerate(entries) if entry.get("commit") == commit), None)
        if at is None:
            raise SnapshotError("That file checkpoint is no longer in this session; only the conversation can go back.")
        return at

    def _save(self, entries: list[dict[str, Any]]) -> None:
        """Through a temporary file: an interrupted write must not leave a truncated index that reads as no
        checkpoints at all (which silently drops the file history of every turn)."""
        tmp = self.index.with_name(f".{self.index.name}.{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps(entries, indent=1) + "\n", encoding="utf-8")
            osutil.replace(tmp, self.index)
        except BaseException:
            with contextlib.suppress(OSError):  # Cleanup must not hide the original write error.
                tmp.unlink()
            raise

    def _commit(self, message: str) -> str:
        with self._locked():
            self._stage()
            self._git("commit", "-q", "--allow-empty", "--no-verify", "-m", message)
            return self._git("rev-parse", "HEAD").strip()

    def checkpoint_async(self, label: str, then: Any, *, after: threading.Event | None = None) -> CheckpointGate:
        gate = CheckpointGate(self, then)
        # Reserve before scheduling: a reply can finish even before the worker gets its first timeslice.
        guard = contextlib.ExitStack()
        # Deletion needs the exclusive lock. Wake waiters only after the shared lock is released (LIFO).
        guard.callback(gate.done.set)
        guard.enter_context(session.checkpointing(self.index.parent))

        def run() -> None:
            with guard:
                self._worker.gate = gate
                commit = None
                try:
                    if after is not None:
                        after.wait()
                    if not gate.expired:
                        commit = self.checkpoint(label)
                finally:
                    with gate.lock:
                        if not gate.recorded:
                            gate.finish(commit)

        try:
            threading.Thread(target=run, name="freehand-snapshot", daemon=True).start()
        except BaseException:
            guard.close()
            raise
        return gate

    def checkpoint(self, label: str) -> str | None:
        """Record the files as they are before a turn. Returns the commit, or None when undo is unavailable."""
        if self._permanent_disabled:
            return None
        gate = getattr(self._worker, "gate", None)
        try:
            commit = self._commit(f"before: {label[:200]}")
        except SnapshotError as exc:
            with gate.lock if gate else contextlib.nullcontext():
                if gate and gate.expired:
                    return None
                self._consecutive_timeouts = self._consecutive_timeouts + 1 if isinstance(exc, SnapshotTimeout) else 0
                if self._consecutive_timeouts >= 2:
                    self._permanent_disabled = True
                reason = "for this session" if self._permanent_disabled else "until the next checkpoint succeeds"
                self.disabled = f"undo is off {reason}: {exc}"
            return None
        with self._locked():
            entries = self.entries()
            # Do not race a cancelled turn into the undo history. Never take this lock during the file scan.
            with gate.lock if gate else contextlib.nullcontext():
                if gate and gate.expired:
                    return None
                entries.append({"commit": commit, "label": label[:200], "time": time.time(),
                                "owner": self.index.parent.name})
                self._save(entries)
                self._consecutive_timeouts = 0
                self.disabled = None
                if gate:
                    gate.finish(commit)
        return commit

    def drop(self, commit: str) -> bool:
        """Forget one checkpoint, under the lock so a checkpoint another process adds meanwhile is not lost."""
        with self._locked():
            entries = self.entries()
            kept = [entry for entry in entries if entry.get("commit") != commit]
            if len(kept) == len(entries):
                return False
            self._save(kept)
            return True

    def finish(self, commit: str, end: str) -> None:
        """Record the end of a turn, so undo cannot claim later edits as that turn's work."""
        with self._locked():
            entries = self.entries()
            for entry in entries:
                if entry["commit"] == commit:
                    entry.update(end=end, end_time=time.time())
            self._save(entries)

    def plan(self, entries: list[dict[str, Any]]) -> tuple[str, list[tuple[str, str, Any, str]]] | None:
        """What going back before *entries* (oldest first) does to each file they changed, as (path, how, result,
        source). The turns' own edits are taken back newest first, as `git revert` would, so what changed between
        and after them stays. *how*: "restore" (no one else touched it), "kept" (taken back around someone else's
        change), "conflict" (someone changed the same lines; *result* is then the file before the first turn),
        "blocked" (files that an overwrite could not give back sit where the file is to return).
        *result*: (mode, object) from commit *source*, merged bytes, or None (no file). Also returns the commit of
        the files now. None for older checkpoints without an end boundary."""
        if not entries or not all(e.get("end") for e in entries):
            return None  # Older snapshots have no end boundary; their original semantics are retained.
        first, last = entries[0], entries[-1]
        # Checkpoints can overlap across processes. A whole-folder snapshot cannot establish authorship then.
        root = self.index.parent.parent
        for index in root.glob("*/snapshots.json"):
            if index == self.index:
                continue
            try:
                others = json.loads(osutil.read_text(index))
                cfg = json.loads(osutil.read_text((index.parent / "config.json")))
            except (OSError, ValueError):
                continue
            if Path(cfg.get("workdir") or "/").resolve() != self.workdir.resolve():
                continue
            for other in others:
                if other.get("owner") != index.parent.name or other.get("commit") in {e["commit"] for e in entries}:
                    continue
                if other.get("time", 0) < last["end_time"] and other.get("end_time", float("inf")) > first["time"]:
                    raise SnapshotError("Another session overlapped this turn in the same folder. Authorship is "
                                        "ambiguous; review the diff and restore individual changes in Git, or use "
                                        "separate worktrees for parallel work.")
        now = self._commit("before safe restore")
        owned = sorted({p for e in entries for _, p in self._pairs(self._git(
            "diff", "--name-status", "--no-renames", "-z", e["commit"], e["end"]))})
        trees = {c: self._tree(c, owned) for c in {now, *(e[k] for e in entries for k in ("commit", "end"))}}
        out = []
        for path in owned:
            result: Any = trees[now].get(path)
            how, source = "restore", now
            for entry in reversed(entries):
                before, after = trees[entry["commit"]].get(path), trees[entry["end"]].get(path)
                if before == after:
                    continue
                if result == after:
                    result, source = before, entry["commit"]
                    continue
                merged = self._merge(result, after, before)
                if merged is None:
                    how, source = "conflict", first["commit"]
                    result = trees[source].get(path)
                    break
                result, how = merged, "kept"
            unchanged = (result == trees[now].get(path) or isinstance(result, bytes)
                         and result == self._text(trees[now].get(path)))
            if not unchanged:
                out.append((path, how, result, source))
        # A folder, or a file left out of snapshots, can sit where a file is to come back. The tree does not list it,
        # so the comparison above takes the path for empty; putting the file back would delete it.
        removed = [self.workdir / path for path, _, result, _ in out if result is None]
        out = [(path, self._in_the_way(self.workdir, self.workdir / path, removed) or how, result, source)
               if result is not None and path not in trees[now] else (path, how, result, source)
               for path, how, result, source in out]
        return now, out

    @staticmethod
    def _in_the_way(root: Path, target: Path, removed: list[Path]) -> str | None:
        """What *target* is to a file coming back there: "conflict" for an empty folder, which an overwrite loses
        nothing by deleting; "blocked" when it is or holds a file not among those being removed anyway, since the
        files put back after an overwrite are those of the tree, and these are not in it under that path."""
        if not os.path.lexists(target):
            return None
        try:
            safepath.check_within(root, target)
        except safepath.OutsideRoot:
            return "conflict"                   # a link on the way: the restore refuses that itself, and says so
        if target.is_dir() and not osutil.is_link(target):
            found = [Path(folder) / name for folder, dirs, files in os.walk(target)
                     for name in files + [d for d in dirs if osutil.is_link(Path(folder) / d)]]
            if not found:
                return "conflict"
        else:
            found = [target]
        going = set()
        for path in removed:
            try:
                info = os.lstat(path)
            except OSError:
                continue
            going.add((info.st_dev, info.st_ino))
        # By file identity, so that undoing a rename in case only, where case is ignored, is not a conflict.
        return "blocked" if any((info.st_dev, info.st_ino) not in going for info in map(os.lstat, found)) else None

    def _tree(self, commit: str, paths: list[str]) -> dict[str, tuple[str, str]]:
        """path -> (mode, object id) in *commit*, for those of *paths* it has."""
        wanted, found = set(paths), {}
        for args in self._batches(["ls-tree", "-r", "-z", "--full-tree", commit, "--"], paths):
            for row in self._git(*args).split("\0"):
                meta, _, path = row.partition("\t")
                if path in wanted:
                    mode, _, oid = meta.split(" ")
                    found[path] = (mode, oid)
        return found

    def _tree_meta(self, commit: str, paths: list[str]) -> dict[str, tuple[str, str, int | None]]:
        """path -> (mode, object id, byte size or None) in *commit*, for those of *paths* it has."""
        wanted, found = set(paths), {}
        for i in range(0, len(paths), 200):
            out = self._git("ls-tree", "-r", "-l", "-z", "--full-tree", commit, "--", *paths[i:i + 200])
            for row in out.split("\0"):
                meta, _, path = row.partition("\t")
                if path in wanted:
                    parts = meta.split()
                    if len(parts) >= 4:
                        mode, _, oid, size = parts[0], parts[1], parts[2], parts[3]
                        found[path] = (mode, oid, int(size) if size.isdigit() else None)
        return found

    def _blob(self, oid: str) -> bytes:
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        out = subprocess.run([*GIT, f"--git-dir={self.git_dir}", "cat-file", "blob", oid], capture_output=True,
                             timeout=TIMEOUT_S, env=env)
        if out.returncode != 0:
            raise SnapshotError(out.stderr.decode("utf-8", "replace").strip()[:500])
        return out.stdout

    def file_texts(
        self,
        commit: str,
        to: str,
        paths: list[str],
        *,
        max_file_bytes: int = 64 * 1024,
        max_total_bytes: int = 256 * 1024,
        max_files: int = 20,
    ) -> dict[str, tuple[str | None, str]]:
        """Before/after UTF-8 text for *paths* between *commit* and *to*, skipping binary, non-regular, or oversized
        files. Returns path -> (old_text, new_text) with old_text=None for added files and new_text="" for deletions."""
        if not paths or max_files <= 0 or max_file_bytes < 0 or max_total_bytes < 0:
            return {}
        if not (self.git_dir / "HEAD").exists():
            raise SnapshotError("snapshot repository does not exist")
        regular = ("100644", "100755")
        out: dict[str, tuple[str | None, str]] = {}
        total_bytes = 0
        with self._locked():
            before_tree = self._tree_meta(commit, paths)
            after_tree = self._tree_meta(to, paths)
            for path in paths:
                if len(out) >= max_files:
                    break
                if path in out:
                    continue
                before = before_tree.get(path)
                after = after_tree.get(path)
                if before is None and after is None:
                    continue
                if before is not None and (before[0] not in regular or before[2] is None or before[2] > max_file_bytes):
                    continue
                if after is not None and (after[0] not in regular or after[2] is None or after[2] > max_file_bytes):
                    continue
                need = (before[2] if before is not None else 0) + (after[2] if after is not None else 0)
                if total_bytes + need > max_total_bytes:
                    continue
                old_raw = self._blob(before[1]) if before is not None else None
                new_raw = self._blob(after[1]) if after is not None else None
                if old_raw is not None and (len(old_raw) > max_file_bytes or b"\0" in old_raw):
                    continue
                if new_raw is not None and (len(new_raw) > max_file_bytes or b"\0" in new_raw):
                    continue
                actual = (len(old_raw) if old_raw is not None else 0) + (len(new_raw) if new_raw is not None else 0)
                if total_bytes + actual > max_total_bytes:
                    continue
                try:
                    old_text = old_raw.decode("utf-8") if old_raw is not None else None
                    new_text = new_raw.decode("utf-8") if new_raw is not None else ""
                except UnicodeDecodeError:
                    continue
                total_bytes += actual
                out[path] = (old_text, new_text)
        return out

    def _text(self, version: Any) -> bytes | None:
        """A version's bytes when lines can be merged: not absent, binary, a link or a nested repository."""
        if isinstance(version, tuple):
            version = self._blob(version[1]) if version[0] in ("100644", "100755") else None
        return version if isinstance(version, bytes) and b"\0" not in version else None

    def _merge(self, ours: Any, base: Any, theirs: Any) -> bytes | None:
        """*ours* with the change from *base* to *theirs* applied, or None when they overlap."""
        texts = [self._text(v) for v in (ours, base, theirs)]
        if any(t is None for t in texts):
            return None
        with tempfile.TemporaryDirectory(prefix="freehand-merge-") as tmp:
            names = []
            for name, data in zip(("current", "turn-end", "turn-start"), texts):
                (Path(tmp) / name).write_bytes(data)
                names.append(str(Path(tmp) / name))
            try:
                out = subprocess.run([*GIT, "merge-file", "-p", *names], capture_output=True, timeout=TIMEOUT_S)
            except (OSError, subprocess.SubprocessError):
                return None
        return out.stdout if out.returncode == 0 else None

    def changes_since(self, commit: str, now: str | None = None) -> list[tuple[str, str]]:
        """(status, path) for every file that differs between *commit* and the files now: A added, M modified,
        D deleted since the checkpoint."""
        now = now or self._commit("now")
        out = self._git("diff", "--name-status", "--no-renames", "-z", commit, now)
        parts = [p for p in out.split("\0") if p]
        return [(parts[i], parts[i + 1]) for i in range(0, len(parts) - 1, 2)]

    def diff(self, commit: str, to: str | None = None, max_chars: int = 400_000, path: str = "",
             paths: list[str] | None = None) -> dict[str, Any]:
        """What changed between *commit* and *to* (the files now when None): each file with its status and line
        counts, and the unified diff (cut at *max_chars*). *path* narrows it to a file or a folder."""
        spec = ["--", path] if path else ["--", *(f":(literal){p}" for p in paths)] if paths else []
        with self._locked():
            to = to or self._commit("now")
            status = dict(reversed(pair) for pair in self._pairs(
                self._git("diff", "--name-status", "--no-renames", "-z", commit, to, *spec)))
            # Git Bash often writes LF into a CRLF checkout. Show the edited lines, not a rewrite of the file.
            # If ignoring CR would hide a changed file entirely, keep the exact diff instead.
            for options in (("--ignore-cr-at-eol",), ()):
                stats = self._git("diff", "--numstat", "--no-renames", "-z", *options, commit, to, *spec)
                if stats.count("\0") == len(status):
                    break
            files = []
            for row in stats.split("\0"):
                added, _, rest = row.partition("\t")
                deleted, _, path = rest.partition("\t")
                if path:
                    files.append({"path": path, "status": status.get(path, "M"), "binary": added == "-",
                                  "added": int(added) if added.isdigit() else 0,
                                  "deleted": int(deleted) if deleted.isdigit() else 0})
            patch = (self._git("diff", "--no-renames", "--no-color", "--no-ext-diff", "--unified=3", *options,
                               commit, to, *spec) if max_chars else "")
        cut = len(patch) > max_chars
        return {"commit": commit, "to": to, "files": files, "patch": patch[:max_chars], "cut": cut}

    @staticmethod
    def _pairs(out: str) -> list[tuple[str, str]]:
        parts = [p for p in out.split("\0") if p]
        return [(parts[i], parts[i + 1]) for i in range(0, len(parts) - 1, 2)]

    def undo(self, require_end: bool = False,
             force: bool = False) -> tuple[dict[str, Any], list[tuple[str, str]]] | None:
        """Take back the last turn's edits and drop its checkpoint. Returns (checkpoint, changes), or None."""
        with self._locked():
            entries = self.entries()
            if not entries:
                return None
            last = entries[-1]
            planned = self.plan([last])
            if require_end and planned is None:
                raise SnapshotError("This checkpoint has no recorded turn end. Its authorship cannot be established; "
                                    "inspect the diff and restore individual files in Git instead.")
            changes = self._restore(last["commit"]) if planned is None else self._apply(*planned, force=force)
            self._save(entries[:-1])
        return last, changes

    def preview_restore_to(self, commit: str) -> list[dict[str, Any]]:
        """What rewinding to *commit* would do to each file, without doing it: its status and line counts, and
        whether someone else's change in it is "kept" or in "conflict" with the turns' own edits."""
        with self._locked():
            entries = self.entries()
            at = self._checkpoint_index(commit, entries)
            planned = self.plan(entries[at:])
            if planned is None:
                raise SnapshotError("These checkpoints have no recorded turn end. Use Git to restore reviewed files.")
            now, steps = planned
            current = self._tree(now, [path for path, *_ in steps])
            self._check_restore([(_status(current.get(path), result), path) for path, _, result, _ in steps])
            stats: dict[str, dict[str, Any]] = {}
            for source in {source for _, how, result, source in steps if not isinstance(result, bytes)}:
                paths = [path for path, _, result, s in steps if s == source and not isinstance(result, bytes)]
                stats.update({f["path"]: f for f in self.diff(now, source, max_chars=0, paths=paths)["files"]})
            files = []
            for path, how, result, _ in steps:
                row = {"path": path, "status": _status(current.get(path), result), "kept": how == "kept",
                       "conflict": how in ("conflict", "blocked"), "binary": False, "added": 0, "deleted": 0}
                if isinstance(result, bytes):
                    old = self._text(current.get(path)) or b""
                    row.update(zip(("added", "deleted"), _counts(old, result)))
                elif path in stats:
                    row.update({k: stats[path][k] for k in ("binary", "added", "deleted")})
                files.append(row)
            return files

    def restore_to(self, commit: str, require_end: bool = False, force: bool = False) -> list[tuple[str, str]]:
        """Rewind: take back the edits of the turns from *commit* on, which and the later checkpoints are dropped.
        A change someone else made to the same lines stops it (SnapshotConflict) unless *force*; the files as they
        were are then in `overwritten` for restore_paths()."""
        with self._locked():
            entries = self.entries()
            at = self._checkpoint_index(commit, entries)
            planned = self.plan(entries[at:])
            if require_end and planned is None:
                raise SnapshotError("These checkpoints have no recorded turn end. Use Git to restore reviewed files.")
            changes = self._restore(commit) if planned is None else self._apply(*planned, force=force)
            self._save(entries[:at])
        return changes

    def _apply(self, now: str, steps: list[tuple[str, str, Any, str]], force: bool = False) -> list[tuple[str, str]]:
        blocked = [path for path, how, _, _ in steps if how == "blocked"]
        if blocked:
            raise SnapshotBlocked(blocked)
        conflicts = [path for path, how, _, _ in steps if how == "conflict"]
        if conflicts and not force:
            raise SnapshotConflict(conflicts)
        current = self._tree(now, [path for path, *_ in steps])
        changes = [(_status(current.get(path), result), path) for path, _, result, _ in steps]
        self._check_restore(changes)
        by_source: dict[str, list[str]] = {}
        for path, _, result, source in steps:
            if result is not None and not isinstance(result, bytes):
                by_source.setdefault(source, []).append(path)
        plan = self._checkout_plan(by_source)
        for path, _, result, _ in steps:
            if result is None:
                self._remove(path)
            elif isinstance(result, bytes):
                self._clear_dir(path)
                safepath.write_bytes(self.workdir, self.workdir / path, result)
            else:
                self._clear_dir(path)
        for args in plan:
            self._git(*args)
        # The files as they were, should the person want back what the overwrite replaced.
        self.overwritten = (now, conflicts) if conflicts else None
        return changes

    def restore_paths(self, commit: str, paths: list[str]) -> list[tuple[str, str]]:
        """Put back only *paths*, of the files that changed since *commit*; the checkpoint stays."""
        return self.restore_selected(commit, paths)[1]

    def restore_selected(self, commit: str, paths: list[str], expected: str | None = None
                         ) -> tuple[str, list[tuple[str, str]]]:
        """Return the pre-restore snapshot too, so recovery can use exactly the version we checked."""
        wanted = set(paths)
        with self._locked():
            now = self._commit("before file restore")
            if expected and self._tree(expected, paths) != self._tree(now, paths):
                raise SnapshotError("The selected files changed. Review the latest changes and try again.")
            changes = [c for c in self.changes_since(commit, now) if c[1] in wanted]
            return now, self._restore(commit, changes)

    def restore(self, commit: str) -> list[tuple[str, str]]:
        """Put back every file that changed since *commit*. Returns those changes."""
        with self._locked():
            return self._restore(commit)

    def _check_restore(self, changes: list[tuple[str, str]]) -> None:
        """Gitlinks save commit IDs, not the repositories that a directory replacement would erase."""
        def check(directory: Path) -> None:
            try:
                (directory / ".git").lstat()
            except (FileNotFoundError, NotADirectoryError):
                return
            path = directory.relative_to(self.workdir).as_posix()
            raise SnapshotError(f"Cannot restore files: nested Git repository at {path}. "
                                "The checkpoint does not contain its files or history. "
                                "No files were changed; checkpoints were kept. "
                                "Restore other files individually or use Git for this repository.")

        def unreadable(error: OSError) -> None:
            raise error

        checked: set[Path] = set()
        try:
            for _, path in changes:
                target = self.workdir / path
                # Every path is checked before anything changes: a link on the way would carry the restore out of
                # the working folder, so the whole restore is refused rather than done in part.
                try:
                    safepath.check_within(self.workdir, target)
                except safepath.OutsideRoot:
                    raise SnapshotError(f"Cannot restore files: {path} is reached through a link or lies outside "
                                        f"{self.workdir}. No files were changed; checkpoints were kept.") from None
                # Old file paths can now be inside a repository, even when that repository is not selected.
                for parent in target.parents:
                    if parent == self.workdir or parent in checked:
                        break
                    check(parent)
                    checked.add(parent)
                if not osutil.is_link(target) and target.is_dir():
                    # Do not follow links: removing a link does not remove the repository it points to.
                    for directory, children, _ in os.walk(target, onerror=unreadable, followlinks=False):
                        check(Path(directory))
                        if osutil.WINDOWS:
                            children[:] = [d for d in children if not osutil.is_link(Path(directory) / d)]
        except OSError as exc:
            raise SnapshotError(f"Cannot check restore paths: {exc}. "
                                "No files were changed; checkpoints were kept.") from None

    def _remove(self, path: str) -> None:
        target = self.workdir / path
        safepath.remove(self.workdir, target)
        parent = target.parent
        while parent != self.workdir and not osutil.is_link(parent) and parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
            parent = parent.parent

    def _clear_dir(self, path: str) -> None:
        target = self.workdir / path
        if target.is_dir() and not target.is_symlink():
            safepath.remove(self.workdir, target)

    def _restore(self, commit: str, changes: list[tuple[str, str]] | None = None) -> list[tuple[str, str]]:
        selected = changes is not None
        if changes is None:
            changes = self.changes_since(commit)
        self._check_restore(changes)
        if selected:
            # Children (including ignored files) aren't part of a single-file restore or its recovery record.
            for status, path in changes:
                target = self.workdir / path
                if not osutil.is_link(target) and target.is_dir():
                    raise SnapshotError(f"Cannot restore {path}: a folder is in the way. No files were changed.")
                if status == "D" and os.path.lexists(target):
                    raise SnapshotError(f"Cannot restore {path}: the current file is not in the snapshot.")
        plan = self._checkout_plan({commit: [path for status, path in changes if status != "A"]})
        for status, path in changes:
            if status == "A":
                self._remove(path)
            elif not selected:
                self._clear_dir(path)
        for args in plan:
            self._git(*args)
        return changes


def _status(now: Any, result: Any) -> str:
    """As changes_since() says it: A (the file is there now, and goes), D (it is not, and comes back), M."""
    return "D" if now is None else "A" if result is None else "M"


def _counts(old: bytes, new: bytes) -> tuple[int, int]:
    added = deleted = 0
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old.splitlines(), new.splitlines(),
                                                      autojunk=False).get_opcodes():
        deleted += (i2 - i1) if op in ("replace", "delete") else 0
        added += (j2 - j1) if op in ("replace", "insert") else 0
    return added, deleted


def _literal(path: str) -> str:
    """A path as a gitignore pattern that matches only itself."""
    out = "".join("\\" + ch if ch in "*?[]\\!#" else ch for ch in path)
    return out[:-1] + "\\ " if out.endswith(" ") else out
