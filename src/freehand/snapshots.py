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
from pathlib import Path
from typing import Any

from freehand import safepath

TIMEOUT_S = 30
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


class Snapshots:
    def __init__(self, session_dir: Path, workdir: Path) -> None:
        own = session_dir / "snapshots.git"          # a session from before the shared store keeps its own
        self.git_dir = own if (own / "HEAD").exists() else store_for(workdir)
        self.index = session_dir / "snapshots.json"
        self.workdir = workdir
        self.disabled: str | None = None
        self._permanent_disabled = False
        self._consecutive_timeouts = 0
        self.overwritten: tuple[str, list[str]] | None = None   # (commit of the files before, paths) after force
        self.lock = threading.RLock()                # a diff asked for from another thread while a turn checkpoints
        self._held = 0                               # how deep this process is inside the file lock
        self._flocked = False
        self._ignore_case: bool | None = None
        home = Path.home().resolve()
        if workdir.resolve() in (home, Path("/")):
            self.disabled = f"undo is off when working directly in {workdir}"
            self._permanent_disabled = True

    def _clear_stale_index_lock(self) -> None:
        try:
            (self.git_dir / "index.lock").unlink(missing_ok=True)
        except OSError:
            pass

    @contextlib.contextmanager
    def _locked(self) -> Any:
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
                    import fcntl
                    fcntl.flock(f, fcntl.LOCK_EX)
                    flocked = True
                except (ImportError, OSError):   # pragma: no cover  (no flock: the thread lock still holds)
                    pass
                self._held = 1
                self._flocked = flocked
                try:
                    if flocked:
                        self._clear_stale_index_lock()
                    yield
                finally:
                    self._held = 0
                    self._flocked = False

    def _git(self, *args: str, check: bool = True) -> str:
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        # The repository sits on FREEHAND_HOME's file system. Where the work tree's ignores case and that one does
        # not (a Windows drive in WSL), git must compare names as the work tree does: otherwise a case-only rename
        # looks like a new file beside the old one, and undo deletes the only copy. Given on every call, so
        # repositories made before this are covered too.
        if self._ignore_case is None:
            self._ignore_case = ignores_case(self.workdir)
        case = ["-c", "core.ignorecase=true"] if self._ignore_case else []
        with self._locked():
            try:
                out = subprocess.run(
                    [*GIT, *case, f"--git-dir={self.git_dir}", f"--work-tree={self.workdir}", *IDENTITY, *args],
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

    def entries(self) -> list[dict[str, Any]]:
        try:
            return json.loads(self.index.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return []

    def _save(self, entries: list[dict[str, Any]]) -> None:
        self.index.write_text(json.dumps(entries, indent=1) + "\n", encoding="utf-8")

    def _commit(self, message: str) -> str:
        with self._locked():
            if not (self.git_dir / "HEAD").exists():
                self._git("init", "-q")
                (self.git_dir / "info").mkdir(exist_ok=True)
                with open(self.git_dir / "info" / "exclude", "a", encoding="utf-8") as f:
                    f.write("\n".join(ALWAYS_LEFT_OUT) + "\n")
                (self.git_dir / "workdir").write_text(str(self.workdir.resolve()) + "\n", encoding="utf-8")
                self._borrow_objects()
            # A nested repository with no commit yet cannot be a gitlink, and `add -A` fails on it (which turned undo
            # off). It is skipped only until it has a commit, so the restore check still sees it then.
            unborn = [p for p in self._leave_out_large() if not self._has_commit(p)]
            self._git("add", "-A", "--", ".", *(f":(exclude,literal){p.rstrip('/')}" for p in unborn))
            self._git("commit", "-q", "--allow-empty", "--no-verify", "-m", message)
            return self._git("rev-parse", "HEAD").strip()

    def _borrow_objects(self) -> None:
        """In a git repository: read the project's objects instead of storing a copy (never written to)."""
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        try:
            out = subprocess.run([*GIT, "rev-parse", "--git-common-dir"], cwd=self.workdir, capture_output=True,
                                 text=True, timeout=TIMEOUT_S, env=env)
        except (OSError, subprocess.SubprocessError):
            return
        common = out.stdout.strip() if out.returncode == 0 else ""
        objects = (self.workdir / common).resolve() / "objects" if common else None
        if objects and objects.is_dir() and objects.resolve() != (self.git_dir / "objects").resolve():
            (self.git_dir / "objects" / "info").mkdir(parents=True, exist_ok=True)
            (self.git_dir / "objects" / "info" / "alternates").write_text(str(objects) + "\n", encoding="utf-8")

    def _has_commit(self, path: str) -> bool:
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        try:
            return subprocess.run([*GIT, "rev-parse", "--verify", "-q", "HEAD"], cwd=self.workdir / path,
                                  capture_output=True, timeout=TIMEOUT_S, env=env).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def _leave_out_large(self) -> list[str]:
        """Files not in the snapshots yet that are larger than MAX_FILE_BYTES: excluded for good (see above).
        Returns the nested git repositories not in the snapshots yet (listed as "name/")."""
        big, nested = [], []
        for path in self._git("ls-files", "--others", "--exclude-standard", "-z").split("\0"):
            if path.endswith("/"):
                nested.append(path)
                continue
            try:
                if path and (self.workdir / path).stat().st_size > MAX_FILE_BYTES:
                    big.append(path)
            except OSError:
                continue
        if big:
            with open(self.git_dir / "info" / "exclude", "a", encoding="utf-8") as f:
                f.write("".join("/" + _literal(p) + "\n" for p in big))
        self.left_out = getattr(self, "left_out", 0) + len(big)
        return nested

    def checkpoint_async(self, label: str, then: Any, lock: Any = None) -> threading.Event:
        """checkpoint() in a thread of its own, so a turn's first model call does not wait for it; *then* gets the
        commit. The event is set once both are done: the agent runs no command before (Agent.tools_gate)."""
        done = threading.Event()

        def run() -> None:
            commit = None
            try:
                if lock is not None:
                    with lock:
                        commit = self.checkpoint(label)
                else:
                    commit = self.checkpoint(label)
            finally:
                try:
                    then(commit)
                finally:
                    done.set()
        threading.Thread(target=run, name="freehand-snapshot", daemon=True).start()
        return done

    def checkpoint(self, label: str) -> str | None:
        """Record the files as they are before a turn. Returns the commit, or None when undo is unavailable."""
        if self._permanent_disabled:
            return None
        try:
            commit = self._commit(f"before: {label[:200]}")
        except SnapshotTimeout as exc:
            self._consecutive_timeouts += 1
            if self._consecutive_timeouts >= 2:
                self._permanent_disabled = True
                self.disabled = f"undo is off for this session: {exc}"
            else:
                self.disabled = f"undo is off until the next checkpoint succeeds: {exc}"
            return None
        except SnapshotError as exc:
            self._consecutive_timeouts = 0
            reason = "for this session" if self._permanent_disabled else "until the next checkpoint succeeds"
            self.disabled = f"undo is off {reason}: {exc}"
            return None
        self._consecutive_timeouts = 0
        self.disabled = None
        entries = self.entries()
        entries.append({"commit": commit, "label": label[:200], "time": time.time(),
                        "owner": self.index.parent.name})
        self._save(entries)
        return commit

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
        change), "conflict" (someone changed the same lines; *result* is then the file before the first turn).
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
                others = json.loads(index.read_text(encoding="utf-8"))
                cfg = json.loads((index.parent / "config.json").read_text(encoding="utf-8"))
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
        return now, out

    def _tree(self, commit: str, paths: list[str]) -> dict[str, tuple[str, str]]:
        """path -> (mode, object id) in *commit*, for those of *paths* it has."""
        wanted, found = set(paths), {}
        for i in range(0, len(paths), 200):
            for row in self._git("ls-tree", "-r", "-z", "--full-tree", commit, "--", *paths[i:i + 200]).split("\0"):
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

    def changes_since(self, commit: str) -> list[tuple[str, str]]:
        """(status, path) for every file that differs between *commit* and the files now: A added, M modified,
        D deleted since the checkpoint."""
        now = self._commit("now")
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
            files = []
            for row in self._git("diff", "--numstat", "--no-renames", "-z", commit, to, *spec).split("\0"):
                added, _, rest = row.partition("\t")
                deleted, _, path = rest.partition("\t")
                if path:
                    files.append({"path": path, "status": status.get(path, "M"), "binary": added == "-",
                                  "added": int(added) if added.isdigit() else 0,
                                  "deleted": int(deleted) if deleted.isdigit() else 0})
            patch = (self._git("diff", "--no-renames", "--no-color", "--no-ext-diff", "--unified=3", commit, to, *spec)
                     if max_chars else "")
        cut = len(patch) > max_chars
        return {"commit": commit, "to": to, "files": files, "patch": patch[:max_chars], "cut": cut}

    @staticmethod
    def _pairs(out: str) -> list[tuple[str, str]]:
        parts = [p for p in out.split("\0") if p]
        return [(parts[i], parts[i + 1]) for i in range(0, len(parts) - 1, 2)]

    def undo(self, require_end: bool = False,
             force: bool = False) -> tuple[dict[str, Any], list[tuple[str, str]]] | None:
        """Take back the last turn's edits and drop its checkpoint. Returns (checkpoint, changes), or None."""
        entries = self.entries()
        if not entries:
            return None
        last = entries[-1]
        with self._locked():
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
            at = next((i for i, e in enumerate(entries) if e["commit"] == commit), len(entries))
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
                       "conflict": how == "conflict", "binary": False, "added": 0, "deleted": 0}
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
            at = next((i for i, e in enumerate(entries) if e["commit"] == commit), len(entries))
            planned = self.plan(entries[at:])
            if require_end and planned is None:
                raise SnapshotError("These checkpoints have no recorded turn end. Use Git to restore reviewed files.")
            changes = self._restore(commit) if planned is None else self._apply(*planned, force=force)
            self._save(entries[:at])
        return changes

    def _apply(self, now: str, steps: list[tuple[str, str, Any, str]], force: bool = False) -> list[tuple[str, str]]:
        conflicts = [path for path, how, _, _ in steps if how == "conflict"]
        if conflicts and not force:
            raise SnapshotConflict(conflicts)
        current = self._tree(now, [path for path, *_ in steps])
        changes = [(_status(current.get(path), result), path) for path, _, result, _ in steps]
        self._check_restore(changes)
        by_source: dict[str, list[str]] = {}
        for path, _, result, source in steps:
            if result is None:
                self._remove(path)
            elif isinstance(result, bytes):
                self._clear_dir(path)
                safepath.write_bytes(self.workdir, self.workdir / path, result)
            else:
                self._clear_dir(path)
                by_source.setdefault(source, []).append(path)
        for source, paths in by_source.items():
            for i in range(0, len(paths), 200):
                self._git("checkout", source, "--", *(f":(literal){p}" for p in paths[i:i + 200]))
        # The files as they were, should the person want back what the overwrite replaced.
        self.overwritten = (now, conflicts) if conflicts else None
        return changes

    def restore_paths(self, commit: str, paths: list[str]) -> list[tuple[str, str]]:
        """Put back only *paths*, of the files that changed since *commit*; the checkpoint stays."""
        wanted = set(paths)
        with self._locked():
            return self._restore(commit, [c for c in self.changes_since(commit) if c[1] in wanted])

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
                if target.is_dir() and not target.is_symlink():
                    # Do not follow links: removing a link does not remove the repository it points to.
                    for directory, _, _ in os.walk(target, onerror=unreadable, followlinks=False):
                        check(Path(directory))
        except OSError as exc:
            raise SnapshotError(f"Cannot check restore paths: {exc}. "
                                "No files were changed; checkpoints were kept.") from None

    def _remove(self, path: str) -> None:
        target = self.workdir / path
        safepath.remove(self.workdir, target)
        parent = target.parent
        while parent != self.workdir and not parent.is_symlink() and parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
            parent = parent.parent

    def _clear_dir(self, path: str) -> None:
        target = self.workdir / path
        if target.is_dir() and not target.is_symlink():
            safepath.remove(self.workdir, target)

    def _restore(self, commit: str, changes: list[tuple[str, str]] | None = None) -> list[tuple[str, str]]:
        if changes is None:
            changes = self.changes_since(commit)
        self._check_restore(changes)
        to_checkout: list[str] = []
        for status, path in changes:
            if status == "A":
                self._remove(path)
            else:
                self._clear_dir(path)
                to_checkout.append(path)
        for i in range(0, len(to_checkout), 200):
            self._git("checkout", commit, "--", *(f":(literal){p}" for p in to_checkout[i:i + 200]))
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
