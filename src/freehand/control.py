"""A session driven by a program instead of the terminal interface: the web and desktop interface (server.py).

A Controller owns one session's Agent. It runs each turn in a thread, as the terminal interface does (a snapshot of
the files first, the environment and instructions in front of the first message, messages typed meanwhile delivered at
the model's next step), and reports what happens as plain dicts to whoever listens. What has happened before is read
back from the journal with history(), in the same shapes.
"""
from __future__ import annotations

import base64
import codecs
import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Callable, NamedTuple

from freehand import attachments, btw, export, hooks, inputs, questions, rewinds, session, ui
from freehand.runtime import imagefiles, osutil
from freehand.runtime.agent import Agent, Cancelled, Resume, SessionBusy, image_part
from freehand.snapshots import SnapshotError, Snapshots
from freehand.suggestions import Suggestions

OUTPUT_MAX = 20000            # characters of a command's output sent to an interface; the whole is in the session
TAIL_EVERY_S = 0.2            # how often a running command's output file is read for the interface
WATCH_EVERY_S = 0.5           # how often the journal is looked at for what another Freehand process does
IMAGES_MAX = attachments.IMAGES_MAX


def doing(event: dict[str, Any], was: dict[str, Any] | None) -> dict[str, Any] | None:
    """What a turn is at after *event*: thinking, writing, running a command (its first line) or another tool,
    retrying, compacting; None once it ended. Events that say nothing new keep *was*.

    Keep a manual retry visible until the first response event, not just until the request starts."""
    kind = event.get("type")
    if kind == "model_call" and was and was["kind"] == "retrying":
        return was
    if kind in ("model_call", "reasoning", "tool_end", "retry_end"):
        return was if was and was["kind"] == "thinking" else {"kind": "thinking"}
    if kind == "text":
        return was if was and was["kind"] == "writing" else {"kind": "writing"}
    if kind == "tool_start":
        args = event.get("args") if isinstance(event.get("args"), dict) else {}
        description = args.get("description")
        description = " ".join(description.split())[:120] if isinstance(description, str) else ""
        line = description or next((ln.strip() for ln in str(args.get("command") or "").splitlines() if ln.strip()), "")
        label = {"label": description} if description else {}
        return ({"kind": "command", "text": line[:160], **label} if event.get("name") == "bash"
                else {"kind": "tool", "text": str(event.get("name") or ""), **label})
    if kind in ("turn_resume", "retry"):
        return {"kind": "retrying"}
    if kind == "compaction_start":
        return {"kind": "compacting"}
    if kind in ("turn_end", "idle", "interrupt"):
        return None
    return was

class ControlError(Exception):
    """Something the person has to know about before a turn can start; the message is for them, *detail* (what a
    tool said) for a bug report."""

    def __init__(self, message: str = "", detail: str = "") -> None:
        super().__init__(message)
        self.detail = detail


def clip(text: str, limit: int = OUTPUT_MAX) -> str:
    if len(text) <= limit:
        return text
    return text[: limit // 2] + f"\n… {len(text) - limit:,} characters …\n" + text[-limit // 2:]


def edit_event(data: dict[str, Any], you: bool) -> dict[str, Any]:
    if data.get("viewed"):
        return {"type": "context_edit", "viewed": True, "note": ui.viewed_note(data["viewed"])}
    before, after = data.get("tokens_before"), data.get("tokens_after_est")
    return {"type": "context_edit", "you": you, "note": ui.edit_note(data),
            "tokens_before": before, "tokens_after": after}


class TurnStart(NamedTuple):
    offset: int
    line: int
    images: int
    preview: str = ""
    at: float = 0


class HistoryIndex:
    """Keep turn boundaries and a small parsed tail, never the (much larger) command outputs.

    Journal writes append, even a rewind. Image files from withdrawn messages still occupy their original slots.
    Older pages end at the next visible question, so a queued message and its work always travel together.
    """
    LINES = 420
    BYTES = 512 * 1024
    TURNS = 32

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.stamp: os.stat_result | None = None
        self.turns: list[TurnStart] = []
        self.tail: deque[tuple[int, dict[str, Any]]] = deque(maxlen=self.LINES)
        self.lines = self.images = 0

    def _extend(self, stream, stamp: os.stat_result) -> None:
        prev = self.stamp
        if prev and os.path.samestat(prev, stamp):
            if prev.st_size == stamp.st_size and prev.st_mtime_ns == stamp.st_mtime_ns:
                return
            if prev.st_size < stamp.st_size:
                stream.seek(prev.st_size)
        if not stream.tell():
            self.turns.clear()
            self.tail.clear()
            self.lines = self.images = 0
        self.stamp = None
        complete = True
        while (offset := stream.tell()) < stamp.st_size:
            raw = stream.readline(stamp.st_size - offset)
            if not raw:
                return
            if not raw.endswith(b"\n"):
                # A writer can still be finishing a record. Never cache that boundary.
                complete = False
            try:
                ev = json.loads(raw)
            except ValueError:
                continue
            if ev.get("kind") == "user":
                if not ev.get("queued") and not ev.get("context_only"):
                    preview = export.user_text(str(ev.get("text", "")))[:240]
                    self.turns.append(TurnStart(offset, self.lines, self.images, preview, ev.get("ts") or 0))
                self.images += int(ev.get("images") or 0)
            elif ev.get("kind") == "rewind":
                del self.turns[max(0, int(ev.get("users") or 0)):]
            self.lines += 1
            self.tail.append((offset, ev))
            while self.tail and stream.tell() - self.tail[0][0] > self.BYTES:
                self.tail.popleft()
        if complete:
            self.stamp = stamp

    def page(self, d: Path, before: str = "", *, sent_only: bool = False) -> dict[str, Any] | None:
        try:
            stream = (d / "log" / "journal.jsonl").open("rb")
        except FileNotFoundError:
            return None if before else {"history": [], "older": None}
        with stream, self.lock:
            stamp = os.fstat(stream.fileno())
            self._extend(stream, stamp)
            end = len(self.turns)
            stop = TurnStart(stamp.st_size, self.lines, self.images)
            if before:
                end = int(before.split(":")[0])
                if not 0 < end < len(self.turns) or before != f"{end}:{self.turns[end].offset}":
                    return None  # the selected turn was rewound, not merely followed by more turns
                stop = self.turns[end]
            first = max(0, end - 1)
            while first > max(0, end - self.TURNS):
                prev = self.turns[first - 1]
                if stop.line - prev.line > self.LINES or stop.offset - prev.offset > self.BYTES:
                    break
                first -= 1
            start = self.turns[first] if first else TurnStart(0, 0, 0)
            previews = [] if before else [{"text": t.preview, "at": t.at} for t in self.turns[:first]]
            if self.tail and start.offset >= self.tail[0][0]:
                records = [ev for pos, ev in self.tail if start.offset <= pos < stop.offset]
            else:
                stream.seek(start.offset)
                records = []
                for raw in stream.read(stop.offset - start.offset).splitlines():
                    try:
                        records.append(json.loads(raw))
                    except ValueError:
                        continue
        older = f"{first}:{start.offset}" if first else None
        if sent_only:
            # The composer needs full messages, including queued ones, but not the work between them.
            inputs = (ev for ev in records if ev.get("kind") in ("user", "rewind"))
            sent = [e["text"] for e in export.timeline(d, inputs, first) if e["kind"] == "user"]
            return {"sent": sent, "older": older}
        return {"history": history(d, records, first, start.images), "previews": previews, "older": older}


def history(d: Path, records: list[dict[str, Any]] | None = None, first: int = 0,
            image_offset: int = 0) -> list[dict[str, Any]]:
    """The session so far as the events an interface shows, from its journal. "at" is when each happened, where the
    journal says: how long a turn took is read from it."""
    out: list[dict[str, Any]] = []
    asked = first
    for e in export.timeline(d, records, first, image_offset=image_offset):
        k = e["kind"]
        if k == "user":
            entry = {"type": "user", "text": e["text"], "queued": bool(e.get("queued")), "images": e.get("images", 0),
                     "at": e.get("ts"), "pictures": [p.name for p in e["pictures"]]}
            if not e.get("queued"):
                entry["n"] = asked               # which of the person's messages this is: what a rewind names
                asked += 1
            out.append(entry)
        elif k == "shared":
            out.append({"type": "shared", "text": clip(e["text"])})
        elif k == "assistant":
            out.append({"type": "assistant", "text": e["text"], "at": e.get("ts"), "turn": e.get("turn")})
        elif k == "reasoning":
            out.append({"type": "thought", "text": e["text"], "at": e.get("ts")})
        elif k == "finish":
            out.append({"type": "finish", "summary": e["summary"], "at": e.get("ts")})
        elif k == "edit":
            keys = ("tokens_before", "tokens_after_est", "before", "after", "viewed", "images_before", "images_after")
            out.append(edit_event({key: e.get(key) for key in keys}, bool(e.get("you"))))
        elif k in ("compaction", "compaction_failed"):
            out.append({"type": "compaction", "note": ui.compaction_note(e)})
        elif k == "interrupt":
            if out and out[-1]["type"] == "assistant":
                out[-1]["cut"] = True                    # what the model was writing when it was stopped
            out.append({"type": "interrupt", "at": e.get("ts")})
        elif k == "refusal":
            out.append({"type": "turn_end", "status": "stopped_refusal", "summary": ""})
        elif k == "turn_resume":
            out.append({"type": k, "at": e.get("ts")})
        elif k == "turn_end":
            out.append({"type": k, "status": e["status"], "summary": e["summary"], "at": e.get("ts"),
                        "turn": e.get("turn")})
        elif k == "changes":
            out.append({"type": "changes", "files": e["files"], "commit": e.get("commit"), "to": e.get("to")})
        elif k in ("bash", "apply_patch", "view_image", "request_user_input"):
            r = e.get("result") or {}
            args = e["args"] if "_truncated" not in e["args"] else {"command": e["args"]["_truncated"]}
            entry = {"type": "tool", "name": k, "args": args, "done": bool(r), "ok": True, "status": "",
                     "at": r.get("ts")}
            if k == "bash" and r:
                took = f"{float(r.get('duration_s') or 0):.1f}s"
                ok = r.get("exit_code") == 0 and not r.get("killed")
                entry.update(output=clip(export.bash_output(e).rstrip("\n")), ok=ok,
                             status=(f"killed after {took}" if r.get("killed") else took if ok
                                     else f"exit {r.get('exit_code')} · {took}"))
            elif k == "request_user_input" and r:
                entry["status"], entry["output"] = questions.receipt(r["result"])
                entry["answers"] = questions.answered(r["result"])
                entry["request"] = questions.pending_id(r["result"])
                entry["asked_at"] = e.get("called")          # the wait for an answer is not the model's work
            elif not r:
                entry.update(ok=False, status="stopped" if e.get("stopped") else "no result")
            out.append(entry)
    return out


def item_summary(item: Any) -> dict[str, Any]:
    """One item of the transcript for the context view: what it is, how big, and how it starts. The three APIs keep
    different shapes; this reads all of them."""
    size = len(json.dumps(item, ensure_ascii=False))
    kind, texts = "note", []
    if isinstance(item, dict):
        role, typ = item.get("role"), item.get("type")
        content = item.get("content")
        blocks = content if isinstance(content, list) else []
        types = {b.get("type") for b in blocks if isinstance(b, dict)}
        if typ == "reasoning" or types & {"thinking", "redacted_thinking"} and not types & {"text", "tool_use"}:
            kind = "reasoning"
        elif typ == "function_call" or role == "assistant" and (item.get("tool_calls") or "tool_use" in types):
            kind = "call"
        elif typ == "function_call_output" or role == "tool" or "tool_result" in types:
            kind = "result"
        elif role == "user":
            kind = "user"
        elif role == "assistant":
            kind = "assistant"
        if isinstance(content, str):
            texts.append(content)
        for b in blocks:
            if isinstance(b, dict):
                texts.append(str(b.get("text") or b.get("content") or (b.get("input") or {}).get("command") or ""))
        texts.append(str(item.get("output") or ""))
        texts += [str(part.get("text") or "") for part in item.get("summary") or [] if isinstance(part, dict)]
        if typ == "function_call":
            try:
                texts.append(str(json.loads(item.get("arguments") or "{}").get("command") or item.get("arguments")))
            except ValueError:
                texts.append(str(item.get("arguments")))
        for call in item.get("tool_calls") or []:
            texts.append(str((call.get("function") or {}).get("arguments") or ""))
    images = json.dumps(item).count('"input_image"') + json.dumps(item).count('"image"') if size < 5_000_000 else 0
    preview = " ".join(" ".join(t for t in texts if t).split())[:160]
    if kind == "user" and preview.startswith("[harness]"):
        kind = "note"
    return {"kind": kind, "chars": size, "preview": preview, "images": images}


said_item = ui.said_item


class Controller:
    def __init__(self, session_dir: Path, cwd: Path, *, user_input: bool = False) -> None:
        self.dir, self.cwd = session_dir, cwd
        self.history_index = HistoryIndex()
        self.lock = threading.RLock()
        self.agent = Agent(session_dir)
        self.questions = questions.Questions(self.lock, self.questions_changed, self.send)
        if user_input:
            self.agent.user_input = self.questions
        self.agent.log_to_stderr = False
        self.agent.observer = self.observe
        self.agent.steerable = True                # someone types here: a message can steer a running response
        hooks.attach(self.agent, session_dir, cwd)
        resumed = bool(self.agent.start())
        session.apply_conversation_settings(self.agent)
        self.fresh = not resumed or not self.agent.items
        self.snaps = Snapshots(session_dir, Path(self.agent.cfg.get("workdir") or cwd))
        self.listeners: list[Callable[[dict[str, Any]], Any]] = []
        self.busy = False
        self.stopping = False
        self._interrupted_event: dict[str, Any] | None = None
        self.worker: threading.Thread | None = None
        self.queued: list[str] = []
        self.waiting: list[dict[str, Any]] = []
        self._chat_effort: str | None = None  # while a queued turn uses its own level
        self.deferred: list[tuple[str, list[tuple[str, bytes]]]] = []
        self.shell_proc: list[Any] | None = None       # the `!command` running, for Esc to stop
        self.shell_cancel: threading.Event | None = None
        self.pending: dict[str, Any] = {}       # settings chosen mid-turn take effect once it is over
        self.tail: threading.Event | None = None          # set to stop reading the running command's output
        # Several file-revert notices can be visible at once. Never use the forced rewind's recovery slot.
        self.file_reverts: dict[str, tuple[str, list[str]]] = {}
        self._last_snap: threading.Event | None = None    # latest background snapshot, awaited by undo/rewind/branch
        self.retry: dict[str, Any] | None = None
        self.doing: dict[str, Any] | None = None          # what a working turn is at now, for Activity to show
        self.transport_notice: dict[str, Any] | None = None
        self.buffer: deque[dict[str, Any]] = deque(maxlen=500)   # recent events for SSE Last-Event-ID replay
        # A tab can leave before a follow-up is returned. Keep it until the draft save succeeds.
        self._returns = self.dir / ".state" / "returns"
        self.pending_returns = self._read_returns()
        self.seq = max((event["seq"] for event in self.pending_returns.values()), default=0)
        self.titling = False
        self.asked_at = 0.0                               # when the person last sent a message that started a turn
        self._said, self._said_at = "", -1                # the reply being streamed, and the items before it
        self._said_turn: int | None = None
        self._reply_start = 0                             # journal offset before the current call
        # Another Freehand process (the terminal, a second server) may run a turn of this session: it holds the
        # session's lock, and what it does goes into the journal. A watcher follows it for the page.
        self.elsewhere = self.locked_elsewhere()
        self.elsewhere_since: float | None = None
        self.journal_size = self._journal_size()          # how much of the journal this process has accounted for
        self._closed = threading.Event()
        self.mcp_names: list[str] | None = None
        self.mcp_refresh: str | None = None
        self.side: tuple[str, btw.Question] | None = None
        self.suggestions = Suggestions(self.dir / ".state" / "suggestion.json", self.publish_suggestion)
        try:
            marker = json.loads(osutil.read_text((self.dir / ".state" / "workbench.json")))
        except (OSError, ValueError):
            marker = {}
        self.suggestion_turn = (marker.get("turn_id") if isinstance(marker, dict)
                                and marker.get("outcome") in ("replied", "done") else None)
        threading.Thread(target=self.watch, name="freehand-watch", daemon=True).start()

    # ---- what listeners get --------------------------------------------------------------------------------------- #
    def _read_returns(self) -> dict[str, dict[str, Any]]:
        pending = []
        for path in self._returns.glob("*.json"):
            try:
                event = json.loads(osutil.read_text(path))
            except (OSError, ValueError):
                continue
            if (isinstance(event, dict) and event.get("return_id") == path.stem and event.get("type") == "returned"
                    and isinstance(event.get("seq"), int) and isinstance(event.get("texts"), list)
                    and isinstance(event.get("images"), list)):
                pending.append(event)
        pending.sort(key=lambda event: event["seq"])
        return {event["return_id"]: event for event in pending}

    def acknowledge_return(self, return_id: str) -> None:
        with self.lock:
            if return_id in self.pending_returns:
                (self._returns / f"{return_id}.json").unlink(missing_ok=True)
                del self.pending_returns[return_id]

    def emit(self, event: dict[str, Any]) -> None:
        if event.get("type") == "turn_end":
            self.suggestion_turn = uuid.uuid4().hex if event.get("status") in ("replied", "done") else None
            try:
                session._atomic_write_json(self.dir / ".state" / "workbench.json",
                                           {"outcome": event.get("status"), "time": time.time(),
                                            "turn_id": self.suggestion_turn,
                                            "summary": str(event.get("summary") or "")[:300]})
            except OSError:
                pass  # An optional inbox marker must not make an otherwise completed turn fail.
        with self.lock:
            kind = event.get("type")
            if kind == "retry":
                self.retry = dict(event)
            elif kind in ("model_call", "text", "reasoning", "tool_start", "retry_end", "turn_end",
                          "transport_fallback"):
                self.retry = None
            self.doing = doing(event, self.doing)
            if kind == "transport_fallback":
                self.transport_notice = dict(event)
            elif kind in ("model_call", "turn_end"):
                self.transport_notice = None
            if kind == "text":                        # with its number, for a page that opens between two of them
                self._said += event["delta"]
            elif kind == "turn_end":
                self._said = ""
            self.seq += 1
            event = {**event, "seq": self.seq}
            if kind == "returned":
                event["return_id"] = uuid.uuid4().hex
                self.pending_returns[event["return_id"]] = event
            elif kind == "turn_end" and event.get("status") == "interrupted" and event.get("give_back"):
                # Keep stopped follow-ups until a tab saves them, so switching chats mid-Stop cannot lose them.
                return_id = uuid.uuid4().hex
                event["return_id"] = return_id
                self.pending_returns[return_id] = {
                    "type": "returned",
                    "texts": list(event["give_back"]),
                    "images": list(event.get("returned_images") or []),
                    "return_id": return_id,
                    "seq": self.seq,
                }
            if kind in ("returned", "turn_end") and event.get("return_id") in self.pending_returns:
                # Activity can stop a chat that no tab will open again before the service exits.
                key = event["return_id"]
                try:
                    session._atomic_write_json(self._returns / f"{key}.json", self.pending_returns[key])
                except OSError:
                    pass  # Still deliver the in-memory copy to any connected tab.
            self.buffer.append(event)
            listeners = list(self.listeners)
        for listener in listeners:
            try:
                listener(event)
            except Exception:  # noqa: BLE001  (an interface that went away must not stop the turn)
                pass

    def _reply_written(self, start: int, size: int) -> bool:
        # The agent appends to items before writing the assistant record. Only the latter is visible to history.
        if size <= start:
            return False
        with (self.dir / "log" / "journal.jsonl").open("rb") as stream:
            stream.seek(start)
            while stream.tell() < size:
                line = stream.readline(size - stream.tell())
                if not line:
                    break
                try:
                    if json.loads(line).get("kind") == "assistant":
                        return True
                except ValueError:
                    continue  # a partial record is not visible to history either
        return False

    def opening_history(self, recent: bool) -> dict[str, Any] | None:
        # A reply can move from the live buffer to the journal while a page is being read. Retry that handoff,
        # not every text delta, and never hold the stream lock during disk I/O.
        for _ in range(3):
            size = self._journal_size()
            page = self.history_index.page(self.dir) if recent else {"history": history(self.dir)}
            if page is None:
                return None
            with self.lock:
                said, start, seq = self._said, self._reply_start, self.seq
                turn = self._said_turn
                returned = list(self.pending_returns.values())
            if said and self._reply_written(start, size):
                said = ""
            if size == self._journal_size():
                return {**page, "said": said, "said_turn": turn, "seq": seq, "returned": returned}
        return None

    def replay_after(self, last_seq: int) -> list[dict[str, Any]] | None:
        """Events emitted after *last_seq* when still in the ring buffer, or None if the gap is too old."""
        with self.lock:
            if last_seq < 0 or last_seq > self.seq:
                return None
            if last_seq == self.seq:
                return []
            if not self.buffer or self.buffer[0]["seq"] > last_seq + 1:
                return None
            return [ev for ev in self.buffer if ev["seq"] > last_seq]

    def state(self) -> dict[str, Any]:
        """What an interface shows around the conversation: the model, the context, the cost."""
        cfg, m = self.agent.cfg, self.agent.meta
        info = session.info(self.dir)
        with self.lock:
            queued, waiting = list(self.queued), list(self.waiting)
            effort = self._chat_effort or cfg.get("reasoning_effort")
            resuming = bool(self.doing and self.doing["kind"] == "retrying")
        eff = self.effective_cfg()
        return {"id": self.dir.name, "title": info.get("title") or "", "cwd": str(self.cwd), "busy": self.busy,
                "project": session.project_path(info), "stopping": self.stopping,
                "retry": self.retry, "transport_notice": self.transport_notice,
                "resuming": resuming,
                "elsewhere": bool(self.elsewhere and not self.busy),
                "pinned": bool(info.get("pinned")), "archived": bool(info.get("archived")),
                "image_max_bytes": attachments.budget(cfg),
                "model": cfg.get("model"), "reasoning_effort": effort,
                "turn_effort": cfg.get("reasoning_effort"),     # a queued message's own level while it runs
                "efforts": session.model_efforts(eff, eff.get("model")),
                "compaction": cfg.get("compaction"), "progress_updates": cfg.get("progress_updates") is True,
                "request_user_input": cfg.get("request_user_input", True) is True,
                "next_question": cfg.get("next_question") is True, "suggestion_turn": self.suggestion_turn,
                "provider": cfg.get("provider") or "openai-responses", "models_scope": ui.models_scope(cfg),
                # which saved connection it runs on: the picker keeps recent and favorite models per connection
                "connection": cfg.get("connection_id") or "current",
                "account": self.account(), "service": ui.service_text(cfg, str(m.get("auth") or "")),
                "context_tokens": m.get("last_context_tokens") or 0, "context_window": cfg.get("context_window"),
                "context_share": ui.context_share(self.agent), "cost": ui.cost_text(self.agent, long=False),
                "model_calls": m.get("model_calls", 0),
                "since": self.asked_at if self.busy else self.elsewhere_since if self.elsewhere else None,
                "steer": bool(hasattr(self.agent.provider, "steerable") and self.agent.provider.steerable(self.agent)),
                "commands": m.get("bash_calls", 0), "items": len(self.agent.items),
                "undo_off": self.snaps.disabled, "queued": queued,
                "questions": self.questions.snapshot(),
                "queued_messages": waiting, "pending": dict(self.pending)}

    def questions_changed(self) -> None:
        self.emit({"type": "questions_changed", "state": self.state()})

    def answer(self, key: str, answers: list[str] | None) -> None:
        with self.lock:
            if self.stopping:
                raise ControlError("This turn is stopping.")
            try:
                self.questions.answer(key, answers)
            except ValueError as exc:
                raise ControlError(str(exc)) from None

    def side_question(self, key: str, text: str, delta: Callable[[str], None] | None = None,
                      earlier: list[tuple[str, str]] | None = None) -> dict[str, str]:
        with self.lock:
            if self.closed or self.side:
                raise ControlError("This conversation is closed or already answering a side question.")
            question = btw.Question(self.agent, text, earlier)
            self.side = key, question
        try:
            reply = question.answer(delta)  # never hold the main turn's lock across the network
            return {"text": reply, "note": question.note}
        finally:
            with self.lock:
                if self.side and self.side[1] is question:
                    self.side = None

    def cancel_side(self, key: str | None = None) -> None:
        with self.lock:
            if self.side and (key is None or key == self.side[0]):
                self.side[1].cancel()
                self.side = None

    def invalidate_suggestion(self, *, persist: bool = True) -> None:
        self.suggestions.cancel()
        self.suggestion_turn = None
        if not persist:
            return
        path = self.dir / ".state" / "workbench.json"
        try:
            marker = json.loads(osutil.read_text(path))
            if not isinstance(marker, dict):
                return
            marker.pop("turn_id", None)
            session._atomic_write_json(path, marker)
        except (OSError, ValueError):
            pass

    def refresh_conversation_settings(self) -> None:
        with self.lock:
            if self.closed or self.busy:
                return
            was_enabled = self.agent.cfg.get("next_question") is True
            if session.apply_conversation_settings(self.agent):
                if was_enabled and not self.agent.cfg.get("next_question"):
                    self.suggestions.cancel()
                if self.listeners:
                    self.emit({"type": "flags", "state": self.state()})

    def suggest(self, turn: str, *, cancel: bool = False) -> dict[str, Any]:
        with self.lock:
            if not turn or turn != self.suggestion_turn:
                return {"turn": turn, "status": "stale", "text": ""}
            if cancel:
                self.suggestions.cancel(turn)
                return {"turn": turn, "status": "cancelled", "text": ""}
            # Another local service may have disabled suggestions since this tab opened.
            self.refresh_conversation_settings()
            if self.closed or self.busy or self.elsewhere or self.agent.cfg.get("next_question") is not True:
                return {"turn": turn, "status": "disabled", "text": ""}
            return self.suggestions.request(turn, self.agent.cfg, history(self.dir))

    def publish_suggestion(self, result: dict[str, Any]) -> None:
        with self.lock:
            if (not self.closed and not self.busy and result["turn"] == self.suggestion_turn
                    and self.agent.cfg.get("next_question") is True):
                self.emit({"type": "suggestion", **result})

    def account(self) -> str:
        """How this session signs its requests, in the page's words: the terminal's commands are not where a person
        in the browser signs in, and a service of its own address that needs no key is not "not signed in"."""
        text = ui.plan_text(self.agent)
        if session.credentials_problem(self.agent.cfg) is None and (text.startswith("Not signed in")
                                                                     or text.endswith(("no API key", ui.NAME_A_KEY))):
            return f"Using {self.agent.cfg.get('api_base') or 'the configured service'}"
        return (text.replace("/login, or set", "sign in under Settings, or set")
                .replace("no key: freehand login anthropic", "no key: add one under Settings"))

    # ---- another process at work on this session ------------------------------------------------------------------ #
    def _journal_size(self) -> int:
        try:
            return (self.dir / "log" / "journal.jsonl").stat().st_size
        except OSError:
            return 0

    def locked_elsewhere(self) -> bool:
        """Whether another Freehand process runs a turn of this session now: it holds the session's lock. Looked at
        with a shared lock let go at once, and only when there is reason to (see watch), since the other process
        could not take the lock in the moment this one holds it."""
        if not osutil.can_lock() or self.busy:
            return False
        try:
            fd = os.open(session.session_lock_path(self.dir), os.O_RDONLY)
        except OSError:
            return False
        try:
            osutil.lock(fd, exclusive=False, blocking=False)
        except OSError:
            return True
        else:
            osutil.unlock(fd)
            return False
        finally:
            os.close(fd)

    def mine(self) -> None:
        """What this process wrote to the journal is not another's work."""
        self.journal_size = self._journal_size()

    @property
    def closed(self) -> bool:
        return self._closed.is_set()

    @closed.setter
    def closed(self, value: bool) -> None:
        if value:
            self._closed.set()  # wake the watcher now, even when many histories are opened in one polling interval
        else:
            self._closed.clear()

    def can_evict(self) -> bool:
        """Under the controller lock: the hub retains file recoveries separately from the controller."""
        return not (self.busy or self.elsewhere or self.listeners or self.pending_returns
                    or self.questions.pending or (self._last_snap and not self._last_snap.is_set())
                    or self.suggestions.saved.get("status") == "pending")

    def watch(self) -> None:
        """Follow another process's turn: when the journal grows while nothing runs here, the page gets the session
        again as it now is ("external"), with whether that turn still runs; once it ends, this agent takes up its
        transcript, so the next message here goes on from it."""
        while not self._closed.wait(WATCH_EVERY_S):
            if self.busy:
                continue
            size = self._journal_size()
            if size == self.journal_size and not self.elsewhere:
                continue
            was = self.elsewhere
            now = self.locked_elsewhere()
            if size == self.journal_size and now == was:
                continue
            with self.lock:
                if self.busy or self.closed:
                    continue
                try:
                    shown = history(self.dir)
                except (OSError, ValueError):      # a line half written as it was read: looked at again next time
                    continue
                self.invalidate_suggestion(persist=False)
                self.journal_size = size
                self.elsewhere = now
                if not now:
                    self.agent.sync()
                    self.fresh = self.fresh and not self.agent.items
                asks = [e for e in shown if e["type"] == "user" and not e.get("queued")]
                self.elsewhere_since = ((asks[-1].get("at") if asks else None) or time.time()) if now else None
                self.emit({"type": "external", "state": self.state(), "history": shown, "done": was and not now})

    def observe(self, kind: str, data: dict[str, Any]) -> None:
        if kind == "model_call":
            start = self._journal_size()
            with self.lock:
                self._said, self._said_at = "", len(self.agent.items)
                self._said_turn = data.get("turn")
                self._reply_start = start
            self.emit({"type": "model_call", "turn": data.get("turn")})
        elif kind == "stream":
            current = self.doing
            if self.retry or (current and current["kind"] == "retrying"):
                self.emit({"type": "retry_end"})
            event, d = data["event"], data["data"]
            if event == "response.output_text.delta":
                self.emit({"type": "text", "delta": d.get("delta", "")})
            elif event == "response.reasoning_summary_text.delta":
                self.emit({"type": "reasoning", "delta": d.get("delta", "")})
            elif event in ("response.output_item.done", "response.completed", "response.reasoning_summary_part.done"):
                self.emit({"type": "block_end"})
        elif kind == "tool_start":
            self.emit({"type": "tool_start", "name": data["name"], "args": data["args"]})
            if data["name"] == "bash":
                self.follow_output()
        elif kind == "tool_end":
            if self.tail:
                self.tail.set()
            output, ok, status = str(data["result"]), True, ""
            event: dict[str, Any] = {"type": "tool_end", "name": data["name"]}
            if data["name"] == "bash":
                output, ok, status = ui.bash_parts(output)
            elif data["name"] == "request_user_input":
                event["answers"] = questions.answered(output)
                event["request"] = questions.pending_id(output)
                status, output = questions.receipt(output)
                ok = bool(status)
            self.emit({**event, "output": clip(output), "ok": ok, "status": status})
        elif kind in ("compaction_start", "turn_resume"):
            self.emit({"type": kind})
        elif kind in ("compaction", "compaction_failed"):
            self.emit({"type": "compaction", "note": ui.compaction_note(data), "state": self.state()})
        elif kind == "transcript_edit":
            self.emit({**edit_event(data, data.get("when") == "between turns"), "state": self.state()})
        elif kind == "usage":
            self.emit({"type": "usage", **data})
        elif kind == "delivered":
            text = str(data.get("text", ""))
            with self.lock:
                entry = self.forget_waiting(text, "steer")
                pictures = [export.store_image(self.dir, base64.b64decode(p["image_url"].split(",", 1)[1])).name
                            for p in data.get("images", [])]
            self.emit({"type": "user", "text": text, "queued": True,
                       "queue_id": entry.get("id") if entry else None, "images": len(pictures), "pictures": pictures})
        elif kind == "retry":
            self._said = ""                               # the call streams the whole reply again
            self.emit({"type": "retry", **data})
        elif kind == "transport_fallback":
            self._said = ""
            self.emit({"type": kind, **data})

    def follow_output(self) -> None:
        """While a command runs, pass on what it prints. The runtime writes a command's output to a file of its own
        as it comes; that file is read here, so the runtime does not have to know anybody is watching."""
        out_dir = self.agent.out_dir
        try:
            before = set(os.listdir(out_dir))
        except OSError:
            return
        stop = self.tail = threading.Event()

        def read() -> None:
            path, sent, skipped = None, 0, False
            decoder = codecs.getincrementaldecoder("utf-8")("replace")
            while sent < OUTPUT_MAX:
                done = stop.wait(TAIL_EVERY_S)
                if path is None:
                    try:
                        new = sorted(set(os.listdir(out_dir)) - before)
                    except OSError:
                        new = []
                    path = out_dir / new[-1] if new else None
                if path is not None:
                    try:
                        with open(path, "rb") as f:
                            f.seek(decoder_pos[0])
                            raw = f.read(OUTPUT_MAX * 4)
                    except OSError:
                        raw = b""
                    decoder_pos[0] += len(raw)
                    text = decoder.decode(raw)
                    if not skipped and "\n" in text:       # the file's first line is the command itself
                        text, skipped = text.split("\n", 1)[1], True
                    elif not skipped:
                        text = ""
                    if text and not done:
                        sent += len(text)
                        self.emit({"type": "tool_output", "delta": text})
                if done:
                    return

        decoder_pos = [0]
        threading.Thread(target=read, name="freehand-tail", daemon=True).start()

    # ---- turns ---------------------------------------------------------------------------------------------------- #
    def send(self, text: str | Resume, images: list[tuple[str, bytes]] | None = None, mode: str = "steer") -> str:
        """Start a turn, steer the running one, or defer a separate turn until it finishes.
        Returns "started" or "queued". Raises ControlError when there is nothing to sign a request with."""
        if mode not in ("steer", "queue"):
            raise ControlError("Message mode must be steer or queue.")
        if isinstance(text, str):
            text = text.strip()
            if not text and not images:
                raise ControlError("The message is empty.")
            text = text or "(see the image)"
        with self.lock:
            if isinstance(text, Resume):
                self.idle()  # A second click must never be queued as user input.
                self.agent.sync()
                if not self.agent.can_resume(text.turn):
                    raise ControlError("This failed request is no longer current.")
            elif self.busy:
                parts = [image_part(data) for _, data in images or []]
                queue = self.dir / ".state" / "queue"
                attachments = []
                try:
                    for name, data in images or []:
                        picture = export.store_image(queue, data, temporary=True)
                        attachments.append({"name": name, "picture": picture.name})
                except OSError:
                    self.discard_queue_images({"images": attachments})
                    raise
                self.queued.append(text)
                entry = {"id": uuid.uuid4().hex, "text": text, "mode": mode, "images": attachments}
                self.waiting.append(entry)
                if mode == "queue":
                    cfg = self.agent.cfg
                    entry["model"] = self.pending.get("model") or cfg.get("model")
                    entry["connection"] = self.pending.get("connection") or cfg.get("connection_id") or "current"
                    offered = session.model_efforts(cfg, entry["model"])
                    if offered:
                        entry["efforts"] = offered
                        effort = self.pending.get("reasoning_effort") or self._chat_effort or cfg["reasoning_effort"]
                        entry["reasoning_effort"] = session.fit_effort(effort, offered)
                    self.deferred.append((text, list(images or [])))
                else:
                    self.agent.queue_message(text, [p for p in parts if p])
                self.emit({"type": "queue_changed", "state": self.state()})
                return "queued"
            if self.locked_elsewhere():
                self.elsewhere = True
                raise ControlError("The model is working on this session in another Freehand window or terminal. "
                                   "Your message stays in the input: send it once that turn is done.")
            if osutil.WINDOWS and not osutil.find_bash():
                raise ControlError(f"Freehand needs Git Bash: {osutil.NO_BASH}. Then restart Freehand and send again.")
            problem = session.credentials_problem(self.agent.cfg)
            if problem:
                raise ControlError(problem)
            self.invalidate_suggestion()
            self.agent.reset_cancel()
            self.stopping = False
            self.busy = True
            self.asked_at = time.time()
        if isinstance(text, str):
            self.emit({"type": "user", "text": text, "images": len(images or []), "n": self.asked_count()})
        self.worker = threading.Thread(target=self.work, args=(text, images or []), name="freehand-turn", daemon=True)
        self.worker.start()
        return "started"

    def discard_queue_images(self, entry: dict[str, Any]) -> None:
        # Take back reads the images before unqueue. Delivery and Stop have their own copies in memory.
        for image in entry.get("images", []):
            try:
                (self.dir / ".state" / "queue" / "images" / image["picture"]).unlink(missing_ok=True)
            except OSError:
                pass  # A busy preview file must not prevent withdrawal.

    def forget_waiting(self, text: str, mode: str, latest: bool = False) -> dict[str, Any] | None:
        """Delivery and withdrawal must not consume an identical message queued in the other mode."""
        indices = range(len(self.waiting) - 1, -1, -1) if latest else range(len(self.waiting))
        entry = next((self.waiting.pop(i) for i in indices
                      if self.waiting[i]["text"] == text and self.waiting[i]["mode"] == mode), None)
        if entry is not None:
            self.discard_queue_images(entry)
            if text in self.queued:
                self.queued.remove(text)
        return entry

    def set_queue_effort(self, queue_id: str, effort: str) -> None:
        with self.lock:
            for i, entry in enumerate(self.waiting):
                if entry["id"] != queue_id or entry["mode"] != "queue":
                    continue
                if effort not in session.model_efforts(self.agent.cfg, entry.get("model")):
                    raise ControlError("Choose a reasoning effort supported by this model.")
                # Earlier queue snapshots may still be in the event replay buffer.
                self.waiting[i] = {**entry, "reasoning_effort": effort}
                self.emit({"type": "queue_changed", "state": self.state()})
                return
            raise ControlError("This message is no longer waiting for a separate turn.")

    def unqueue(self, text: str, queue_id: str = "") -> None:
        """An ID identifies a particular follow-up even when several have identical text."""
        with self.lock:
            entry = next((e for e in self.waiting if e["id"] == queue_id), None) if queue_id else None
            if queue_id and entry is None:
                raise ControlError("The model has read it already.")
            if entry is not None:
                text = entry["text"]
            if entry is None or entry["mode"] == "queue":
                deferred = [e for e in self.waiting if e["mode"] == "queue"]
                index = next((i for i in range(len(self.deferred) - 1, -1, -1)
                              if (deferred[i]["id"] == queue_id if queue_id else self.deferred[i][0] == text)), None)
                if index is not None:
                    del self.deferred[index]
                    removed = deferred[index] if index < len(deferred) else None
                    if removed:
                        self.waiting.remove(removed)
                        self.discard_queue_images(removed)
                    self.queued.remove(text)
                    self.questions.reopen(text)             # an answer goes back to its question, not to the input
                    self.emit({"type": "unqueued", "text": text, "queue_id": removed["id"] if removed else None,
                               "state": self.state()})
                    return
            if entry is not None:
                matches = [e for e in self.waiting if e["mode"] == "steer" and e["text"] == text]
                if matches[-1] is not entry:
                    raise ControlError("Take back the newest matching message first.")
            if text not in self.queued or not self.agent.unqueue(text):
                raise ControlError("The model has read it already.")
            removed = self.forget_waiting(text, "steer", latest=True)
            self.questions.reopen(text)
            self.emit({"type": "unqueued", "text": text, "queue_id": removed["id"] if removed else None,
                       "state": self.state()})

    def name(self) -> None:
        """The session's name, from its first exchange, when the person has not given it one."""
        title = session.auto_title(self.dir)
        if title:
            self.emit({"type": "title", "title": title})

    def sent(self) -> list[dict[str, Any]]:
        """The person's messages, also the ones delivered mid-turn, oldest first."""
        return [e for e in export.timeline(self.dir) if e["kind"] == "user"]

    def asked(self) -> list[dict[str, Any]]:
        """The messages the person sent as turns (not the ones delivered mid-turn), oldest first."""
        return [e for e in self.sent() if not e.get("queued")]

    def asked_count(self) -> int:
        """How many messages the person sent as turns, without rebuilding the timeline."""
        return export.asked_count(self.dir)

    def work(self, text: str | Resume, images: list[tuple[str, bytes]]) -> None:
        finished = False
        try:
            message: str | Resume | None = text
            effort = None
            while message:
                if not self._turn_with_effort(message, images, effort):
                    break
                with self.lock:
                    if self.stopping:
                        break                        # Stop came while the finished turn's file changes were compared
                    # Apply the choice before taking a follow-up so a failed switch can return it unsent.
                    own = self._next_model()
                    changed = bool(self.pending or own)
                    if changed:
                        problem = self._borrow_model(*own) if own else self.apply_pending()
                        if problem:
                            finished = True
                            self._finish_work(problem)
                            return
                    leftovers = self.agent.take_pending(limit=1)
                    message, parts = leftovers[0] if leftovers else (None, [])
                    mode = "steer"
                    images = [("image", base64.b64decode(p["image_url"].split(",", 1)[1])) for p in parts]
                    if message is None and self.deferred:
                        message, images = self.deferred.pop(0)
                        mode = "queue"
                        parts = [image_part(data) for _, data in images]
                        parts = [p for p in parts if p]
                    if message:
                        entry = self.forget_waiting(message, mode)
                        effort = entry.get("reasoning_effort") if entry else None
                        if changed:
                            self.emit({"type": "queue_changed", "state": self.state()})
                        self.emit({"type": "user", "text": message, "images": len(images),
                                   "queue_id": entry.get("id") if entry else None,
                                   "pics": [p["image_url"] for p in parts], "n": self.asked_count()})
                    else:
                        # No gap for a reply to queue after the last drain but before becoming idle.
                        finished = True
                        self._finish_work()
                        return
        finally:
            if not finished:
                with self.lock:
                    self._finish_work()

    def _next_model(self) -> tuple[str, str] | None:
        """The model and connection of the queued message up next, when the chat's latest choice is another."""
        if not self.deferred or any(e["mode"] == "steer" for e in self.waiting):
            return None
        entry = next((e for e in self.waiting if e["mode"] == "queue"), None)
        if not entry or not entry.get("model"):
            return None
        cfg = self.agent.cfg
        chosen = (self.pending.get("model") or cfg.get("model"),
                  self.pending.get("connection") or cfg.get("connection_id") or "current")
        own = (entry["model"], entry["connection"])
        return own if own != chosen else None

    def _borrow_model(self, model: str, connection: str) -> str | None:
        """Run the next queued message on its own model. The chat's choice stays pending until the queue is done."""
        cfg = self.agent.cfg
        here = cfg.get("connection_id") or "current"
        self.pending.setdefault("model", cfg.get("model"))
        self.pending.setdefault("connection", here)       # a choice without one meant the connection in use then
        if cfg.get("reasoning_effort"):
            self.pending.setdefault("reasoning_effort", cfg["reasoning_effort"])
        if (model, connection) == (cfg.get("model"), here):
            return None
        try:
            self.configure("model", model, connection, between_turns=True, remember=False)
        except ControlError as exc:
            self.apply_pending()                         # the message comes back; the chat keeps its own choice
            return str(exc)
        return None

    def _turn_with_effort(self, message: str | Resume, images: list[tuple[str, bytes]], effort: str | None) -> bool:
        # A queued choice belongs to the whole turn, not to the session or messages queued while it runs.
        cfg = self.agent.cfg
        offered = session.model_efforts(cfg) if effort else []
        level = session.fit_effort(effort, offered) if offered else None
        if not level or level == cfg["reasoning_effort"]:
            return self.turn(message, images)
        with self.lock:
            self._chat_effort = cfg["reasoning_effort"]
            cfg["reasoning_effort"] = level
        try:
            return self.turn(message, images)
        finally:
            with self.lock:
                cfg["reasoning_effort"] = self._chat_effort
                self._chat_effort = None

    def _finish_work(self, problem: str | None = None) -> None:
        if self.tail:
            self.tail.set()
        if self.stopping:
            self.questions.clear()
        self.mine()
        self.busy = False
        self.stopping = False
        self.return_waiting()
        self.queued.clear()
        for entry in self.waiting:
            self.discard_queue_images(entry)
        self.waiting.clear()
        self.deferred.clear()
        problem = problem or self.apply_pending()
        state = self.state()
        # A visible "Stopped" receipt must mean rewind is safe, not that cleanup is still busy.
        stopped, self._interrupted_event = self._interrupted_event, None
        if stopped is not None:
            self.emit({**stopped, "state": state})
        self.emit({"type": "idle", "state": state, **({"problem": problem} if problem else {})})

    def return_waiting(self) -> None:
        # Only withdraw browser steers. The inbox can also contain shared `!` output for the next call.
        # Withdrawal takes the newest match, so walk backwards and restore the original order in the draft.
        unsent = deque()
        for entry in reversed(self.waiting):
            if entry["mode"] == "queue":
                if not self.deferred:  # Stop already returned the follow-ups.
                    continue
                text, files = self.deferred.pop()
                images = [{"name": name, "data": base64.b64encode(data).decode("ascii"),
                           "url": (image_part(data) or {}).get("image_url")} for name, data in files]
            else:
                text = entry["text"]
                parts = self.agent.withdraw_pending(text)
                if parts is None:
                    continue
                images = [{"name": im["name"], "data": part["image_url"].split(",", 1)[1], "url": part["image_url"]}
                          for im, part in zip(entry["images"], parts)]
            unsent.appendleft((text, images))
        if unsent:
            self.emit({"type": "returned", "texts": [text for text, _ in unsent],
                       "images": [im for _, images in unsent for im in images]})

    def effective_cfg(self) -> dict[str, Any]:
        """The session config as it will be once pending mid-turn changes take effect."""
        cfg = dict(self.agent.cfg)
        with self.lock:
            pending = dict(self.pending)
        target = pending.get("connection") or pending.get("connection_switch")
        if target:
            from freehand import connections
            from freehand.workbench import WorkbenchError
            try:
                data = connections.materialize(session.read_settings())
                cid = target
                if cid in data["connections"]:
                    for key in (*session.CONNECTION_SETTINGS, "accounts", "model_defaults", "connection_id"):
                        cfg.pop(key, None)
                    cfg.update(connections.resolve_session_config(cid, data["connections"][cid]))
            except (session.SettingsError, WorkbenchError):
                pass
        if "model" in pending:
            model = pending["model"]
            gw = cfg.get("gateway")
            if gw:
                cfg.update(session.gateway_route(model, gw))
            cfg["model"] = model
            cfg.update(session.model_changes(cfg, model))
        if "reasoning_effort" in pending:
            cfg["reasoning_effort"] = pending["reasoning_effort"]
        if "compaction" in pending:
            cfg["compaction"] = pending["compaction"]
        return cfg

    def apply_pending(self) -> str | None:
        """Settings chosen while the turn ran, set now that it is over (what could not be, said)."""
        session.apply_conversation_settings(self.agent)
        pending, self.pending = self.pending, {}
        connection = pending.pop("connection", None)         # the saved connection of a pending model
        if "connection_switch" in pending:                   # a whole-connection switch (ACP) goes first
            pending["connection"] = pending.pop("connection_switch")
        order = {"connection": 0, "model": 1, "reasoning_effort": 2}
        for key, value in sorted(pending.items(), key=lambda kv: (order.get(kv[0], 3), kv[0])):
            if key == "reasoning_effort":
                offered = session.model_efforts(self.agent.cfg)
                if not offered:
                    continue
                value = session.fit_effort(value, offered)
            try:
                self.configure(key, value, connection if key == "model" else None, between_turns=True)
            except ControlError as exc:
                return str(exc)
        return None

    def turn(self, text: str | Resume, images: list[tuple[str, bytes]]) -> bool:
        self.agent.sync()                    # turns run meanwhile by another Freehand on this session come first
        session.apply_conversation_settings(self.agent)
        resuming = isinstance(text, Resume)
        asked = text if isinstance(text, str) else "Try again"
        at, sent = len(self.agent.items), time.time()
        tools_before = self.agent.meta["tool_calls"]
        entry = {"items": at, "commit": None, "text": asked[:4000], "time": sent}
        if not resuming:
            rewinds.save(self.agent, self.agent.items, sent)
        slot: int | None = None
        snap: dict[str, str | None] = {}

        def record(commit: str | None) -> None:
            with self.lock:
                snap["commit"] = commit
                # A retry has its own file boundary for offline edits, but no new rewindable message.
                if slot is None:
                    if not resuming:
                        self.save_messages(self.messages() + [{**entry, "commit": commit}])
                    return
                # The reply finished first. Only fill in its own placeholder, never a later message's.
                if commit and not resuming:
                    records = self.messages()
                    if slot < len(records) and records[slot] == entry:
                        records[slot]["commit"] = commit
                        self.save_messages(records)
            if commit:
                self.snaps.finish(commit, commit)

        def finish_text() -> None:
            # Whichever finishes last closes the checkpoint. No command ran, so later edits are never this turn's.
            nonlocal slot
            with self.lock:
                if "commit" not in snap:
                    # Session ordering and rewind need this message as soon as the reply goes idle.
                    records = self.messages()
                    slot = len(records)
                    if not resuming:
                        self.save_messages(records + [entry])
                commit = snap.get("commit")
            if commit:
                self.snaps.finish(commit, commit)

        # Consecutive replies may finish before their checkpoints. Keep the records in message order without
        # delaying the next model call; commands still wait for their own checkpoint.
        gate = self.snaps.checkpoint_async(asked.splitlines()[0][:80], record, after=self._last_snap)
        ready = self._last_snap = gate.done
        self.agent.tools_gate = gate
        parts = []
        for _, data in images:
            export.store_image(self.dir, data)
            parts.append(image_part(data))
        if isinstance(text, str):
            if self.fresh:
                trusted = self.agent.cfg.get("project_instructions", True) is not False
                text = session.context_block(self.cwd, project=trusted, mcp_names=self.mcp_names) + text
                self.fresh = False
            elif self.mcp_refresh is not None:
                text = self.mcp_refresh + "\n\n" + text
            self.mcp_refresh = None
        t0 = time.time()
        kept: dict[str, Any] | None = None

        def stopped() -> None:
            # Run by submit() while it still holds the session lock: saved after that, this could replace the turn
            # another window had started meanwhile.
            # The part of a reply on screen when it was stopped stays in the conversation, for the model too: what
            # the person read and answers is what the model goes on from. A call that had ended put its own there.
            nonlocal kept
            cut = self._said.strip() if len(self.agent.items) == self._said_at else ""
            kept = said_item(self.agent.provider.name, cut) if cut else None
            if kept:
                self.agent.journal("assistant", text=cut)
            self.agent.interrupted()
            if kept:
                self.agent.items.append(kept)
                self.agent.save_transcript()
                self.agent.save_meta()

        status = ""
        try:
            status, summary = self.agent.submit(text, [p for p in parts if p], clear_cancel=False, on_cancel=stopped)
        except (Cancelled, KeyboardInterrupt):
            self._said = ""
            pending = self.agent.take_pending()
            with self.lock:
                deferred, self.deferred = self.deferred, []
            pending += [(text, [p for _, data in images if (p := image_part(data))]) for text, images in deferred]
            dropped = [text for text, _ in pending]
            returned_images = [{"name": "image", "data": p["image_url"].split(",", 1)[1], "url": p["image_url"]}
                               for _, parts in pending for p in parts]
            # Never block stop on an unfinished initial snapshot, and skip diffing when no tool ran in this turn.
            if ready.is_set() and self.agent.meta["tool_calls"] > tools_before:
                self.report_changes(snap.get("commit"))
            else:
                finish_text()
            # the person's own messages as typed go back to the input (not_sent also holds shared `!` output)
            self._interrupted_event = {"type": "turn_end", "status": "interrupted", "summary": "",
                                       "not_sent": dropped, "give_back": list(self.queued),
                                       "returned_images": returned_images, "kept": bool(kept)}
            return False
        except SessionBusy:
            ready.wait()
            # taken by another process just now: the message was not sent, and goes back to the input
            self.elsewhere = True
            unsent = [] if resuming else [asked]
            self.emit({"type": "turn_end", "status": "error", "not_sent": unsent, "give_back": unsent,
                       "summary": "The model is working on this session in another Freehand window or terminal; "
                                  "your message was not sent."})
            return False
        except Exception as exc:  # noqa: BLE001
            ready.wait()
            self.report_changes(snap.get("commit"))
            self.emit({"type": "turn_end", "status": "error", "summary": repr(exc), "internal_error": True})
            return False
        finally:
            self.agent.tools_gate = None
            self.questions.finish_turn(status in ("replied", "done"))
        if self.agent.meta["tool_calls"] > tools_before:
            ready.wait()
            self.report_changes(snap.get("commit"))
        else:
            finish_text()
        elapsed_s = round(time.time() - t0, 1)
        self.emit({"type": "turn_end", "status": status, "turn": self.agent.meta["turn"],
                   "summary": summary if status != "replied" else "",
                   "elapsed_s": elapsed_s, "snapshot_warning": self.snaps.disabled if gate.expired else None})
        hooks.run_event("post_turn", {"session": self.dir.name, "cwd": str(self.cwd), "status": status,
                                      "elapsed_s": elapsed_s}, cwd=self.cwd, blocking=False)
        if status in ("replied", "done") and not self.titling and session.auto_titles():
            self.titling = True                           # one try per session opened: a failed one is not repeated
            threading.Thread(target=self.name, name="freehand-title", daemon=True).start()
        return status in ("replied", "done")

    def report_changes(self, commit: str | None) -> None:
        """After a turn: which files it changed, kept in the journal so the conversation shows it again later."""
        if not commit or self.snaps.disabled:
            return
        try:
            found = self.snaps.diff(commit, max_chars=0)
            self.snaps.finish(commit, found["to"])
        except SnapshotError:
            return
        if found["files"]:
            self.agent.journal("changes", files=found["files"][:200], commit=commit, to=found["to"])
            self.emit({"type": "changes", "files": found["files"][:200], "commit": commit, "to": found["to"]})

    def messages(self) -> list[dict[str, Any]]:
        try:
            return json.loads(osutil.read_text((self.dir / "messages.json")))
        except (FileNotFoundError, ValueError):
            return []

    def save_messages(self, records: list[dict[str, Any]]) -> None:
        """messages.json, as the terminal interface keeps it: what a rewind and an undo go back to."""
        session._atomic_write_json(self.dir / "messages.json", records)

    def interrupt(self) -> None:
        with self.lock:
            shell = None if self.shell_proc is None else list(self.shell_proc)
            if self.shell_cancel is not None:
                self.shell_cancel.set()
        if shell is not None:
            if shell:
                inputs.stop_shell(shell[0])
            return
        with self.lock:
            if not self.busy:
                return
            first = not self.stopping
            self.stopping = True
            self.questions.clear()
        if first:
            self.emit({"type": "stopping"})
        self.agent.cancel()

    def _wait_snapshot(self) -> None:
        snap = self._last_snap
        if snap is not None:
            snap.wait()

    def idle(self) -> None:
        if self.busy:
            raise ControlError("This waits until the model is done.")

    # ---- the person's own commands -------------------------------------------------------------------------------- #
    def shell(self, command: str, share: bool = True) -> dict[str, Any]:
        """`!command`: run in the person's shell, in the working directory; the model gets the output with the next
        message unless *share* is off. The words the model reads are the terminal interface's."""
        command = command.strip()
        if not command:
            raise ControlError("There is no command.")
        box: list[Any] = []
        cancel = threading.Event()
        with self.lock:
            if self.shell_proc is not None:
                raise ControlError("A shell command is already running. Stop it before starting another.")
            self.invalidate_suggestion()
            self.shell_proc, self.shell_cancel = box, cancel

        def started(proc: Any) -> None:
            with self.lock:
                box.append(proc)
            if cancel.is_set():
                inputs.stop_shell(proc)

        try:
            self.emit({"type": "shell_start", "command": command})
            rc, output = inputs.run_shell(command, self.cwd, int(self.agent.cfg.get("tool_output_max_chars") or 40000),
                                          started=started)
        finally:
            with self.lock:
                self.shell_proc = self.shell_cancel = None
        if box and inputs.stopped(box[0]):
            output += "\n[stopped]"
        if share:
            shared = f"I ran this command myself:\n$ {command}\n{output.rstrip()}\n[exit {rc}]"
            with self.lock:
                if self.busy:
                    self.agent.queue_message(shared)
                else:
                    try:
                        self.agent.add_user_context(shared)
                    except SessionBusy:
                        # another window runs a turn of this session: its transcript is not this one's to write now
                        share, self.elsewhere = False, True
                    else:
                        self.mine()
        event = {"type": "shell", "command": command, "rc": rc, "output": clip(output.rstrip("\n")), "shared": share}
        self.emit(event)
        return event

    def changes(self, commit: str | None = None, to: str | None = None) -> dict[str, Any]:
        """A diff of the working directory: between two checkpoints of a turn, or (with neither) since the person's
        last message, which is what undo() would put back."""
        self._wait_snapshot()
        if self.snaps.disabled:
            return {"off": self.snaps.disabled, "files": [], "patch": "", "label": ""}
        label = ""
        if commit is None:
            entries = self.snaps.entries()
            if not entries:
                return {"files": [], "patch": "", "label": ""}
            commit, label = entries[-1]["commit"], entries[-1]["label"]
        try:
            return {**self.snaps.diff(commit, to), "label": label}
        except SnapshotError as exc:
            raise ControlError("The saved checkpoint for these changes could not be read, so they cannot be shown "
                               "here. The Git panel still shows the folder's uncommitted changes.",
                               detail=str(exc)) from None

    def undo(self) -> dict[str, Any]:
        """Put the files back as they were before the person's last message; the model is told with the next one."""
        self.idle()
        self.invalidate_suggestion()
        self._wait_snapshot()
        if self.snaps.disabled:
            raise ControlError(self.snaps.disabled)
        entries = self.snaps.entries()
        if not entries:
            raise ControlError("Nothing to undo in this session.")
        try:
            last, done = self.snaps.undo(require_end=True) or (entries[-1], [])
        except SnapshotError as exc:
            raise ControlError(f"The files could not be restored: {exc}") from None
        if done:
            files = ", ".join(p for _, p in done[:20]) + (f" and {len(done) - 20} more" if len(done) > 20 else "")
            self.agent.notes.append(f"[harness] the user undid the file changes made since their message "
                                    f"“{last['label']}”; these files are back to their earlier state: {files}.")
        return {"label": last["label"], "files": [{"status": s, "path": p} for s, p in done]}

    def revert_files(self, paths: list[str], commit: str | None = None, to: str | None = None) -> dict[str, Any]:
        """Unlike undo, restore the entire selected files, including any edits made after the turn."""
        self.idle()
        self.invalidate_suggestion()
        self._wait_snapshot()
        if self.snaps.disabled:
            raise ControlError(self.snaps.disabled)
        entries = self.snaps.entries()
        if not entries:
            raise ControlError("There is no checkpoint to put these files back to.")
        last = entries[-1]
        if commit is not None and last["commit"] != commit:
            raise ControlError("The checkpoint changed. Review the latest changes and try again.")
        try:
            before, done = self.snaps.restore_selected(last["commit"], paths, expected=to)
        except SnapshotError as exc:
            raise ControlError(f"The files could not be restored: {exc}") from None
        if done:
            self.file_reverts[before] = (last["commit"], [p for _, p in done])
            if len(self.file_reverts) > 16:
                del self.file_reverts[next(iter(self.file_reverts))]
            files = ", ".join(p for _, p in done[:20]) + (f" and {len(done) - 20} more" if len(done) > 20 else "")
            self.agent.notes.append(f"[harness] the user undid the file changes made since their message "
                                    f"“{last['label']}”; these files are back to their earlier state: {files}.")
        return {"label": last["label"], "files": [{"status": s, "path": p} for s, p in done],
                "recovery": before if done else None}

    def rewind_preview(self, n: int) -> dict[str, Any]:
        self.idle()
        count, records = self.asked_count(), self.messages()
        if not 0 <= n < count:
            raise ControlError("There is no such message to go back to.")
        at = n - (count - len(records))
        record = records[at] if 0 <= at < len(records) else None
        if self._last_snap is not None and not self._last_snap.is_set():
            return {"files": [],
                    "off": "The file checkpoint is still being saved. Only the conversation will be undone."}
        if (self.snaps.disabled or not record or not record.get("commit")
                or not self.snaps.has_checkpoint(record["commit"])):
            return {"files": [], "off": self.snaps.disabled or "No saved file checkpoint for this message."}
        try:
            return {"files": self.snaps.preview_restore_to(record["commit"])}
        except SnapshotError as exc:
            return {"files": [], "off": str(exc)}

    def rewind(self, n: int, what: str, force: bool = False) -> dict[str, Any]:
        """Back to before the person's message number *n*: the "conversation", the "code", or "both". Returns the
        message's text, for the input, and the files whose changes by someone else *force* overwrote (put_back()
        restores them)."""
        self.idle()
        self.invalidate_suggestion()
        code, talk = what in ("code", "both"), what in ("conversation", "both")
        if code:
            self._wait_snapshot()
        sent = self.sent()
        shown = [e for e in sent if not e.get("queued")]
        if not 0 <= n < len(shown) or what not in ("conversation", "code", "both"):
            raise ControlError("There is no such message to go back to.")
        records = self.messages()
        offset = len(shown) - len(records)                 # records line up with the newest messages
        record = records[n - offset] if 0 <= n - offset < len(records) else None
        firsts = [(e["text"].strip().splitlines() or [""])[0] for e in shown]
        text = shown[n]["text"]
        changes: list[tuple[str, str]] = []
        overwritten: list[str] = []
        if (code and record and record.get("commit") and not self.snaps.disabled
                and self.snaps.has_checkpoint(record["commit"])):
            try:
                changes = self.snaps.restore_to(record["commit"], require_end=True, force=force)
                overwritten = self.snaps.overwritten[1] if self.snaps.overwritten else []
            except SnapshotError as exc:
                raise ControlError(f"The files could not be restored: {exc}") from None
        if not talk and not changes:
            raise ControlError("The files have not changed since this message.")
        exact = True
        if talk:
            items, exact = ui.context_before(self.agent, self.dir, sent, shown[n], record)
            with self.lock:
                ui.go_back(self.agent, items)
                self.questions.clear()
                self.agent.meta.update(status="idle", finish_summary=None)
                self.agent.journal("rewind", users=n)
                self.agent.save_meta()
                self.mine()
                # A background checkpoint may just have filled in an earlier message's placeholder. Keep it,
                # and truncate under the same lock as record() so a late callback cannot restore withdrawn rows.
                self.save_messages(self.messages()[:max(n - offset, 0)])
            self.fresh = self.fresh or not items
        elif code and changes:
            more = f" and {len(changes) - 20} more" if len(changes) > 20 else ""
            listing = ", ".join(p for _, p in changes[:20]) + more
            self.agent.notes.append(f"[harness] the user put the files back as they were before their message "
                                    f"“{firsts[n][:80]}”: {listing}.")
        return {"text": text if talk else "", "files": len(changes) if code else 0, "conversation": talk,
                "overwritten": overwritten, "warning": "" if exact else ui.NOT_EXACT}

    def put_back(self, recovery: str | None = None) -> dict[str, Any]:
        """Put back changes replaced by a single-file revert or forced rewind."""
        self.idle()
        self.invalidate_suggestion()
        self._wait_snapshot()
        expected = None
        if recovery is not None:
            if recovery not in self.file_reverts:
                raise ControlError("This file recovery is no longer available.")
            before = recovery
            expected, paths = self.file_reverts[recovery]
        elif self.snaps.overwritten:
            before, paths = self.snaps.overwritten
        else:
            raise ControlError("There are no overwritten changes to put back.")
        try:
            _, done = self.snaps.restore_selected(before, paths, expected=expected)
        except SnapshotError as exc:
            raise ControlError(f"The files could not be restored: {exc}") from None
        if recovery is not None:
            self.file_reverts.pop(recovery, None)
        else:
            self.snaps.overwritten = None
        if done:
            files = ", ".join(p for _, p in done[:20]) + (f" and {len(done) - 20} more" if len(done) > 20 else "")
            self.agent.notes.append(f"[harness] the user put back their own changes to these files: {files}.")
        return {"files": [{"status": s, "path": p} for s, p in done]}

    def branch(self, n: int) -> Path:
        """A new session holding this one up to the end of the turn the person's message number *n* started: the
        transcript, the journal it is shown from, the images and the file snapshots. This session is left as it is,
        and so are the files in the folder: both sessions work on them."""
        if self.busy:
            raise ControlError("This waits until the model is done.")
        self._wait_snapshot()
        sent = self.sent()
        shown = [e for e in sent if not e.get("queued")]
        if not 0 <= n < len(shown):
            raise ControlError("There is no such reply to branch from.")
        records = self.messages()
        offset = len(shown) - len(records)                 # records line up with the newest messages
        items, kept = list(self.agent.items), records[:max(n + 1 - offset, 0)]
        if n + 1 < len(shown):                             # a reply before the last: cut before the next message
            nxt = n + 1
            record = records[nxt - offset] if 0 <= nxt - offset < len(records) else None
            items, _ = ui.context_before(self.agent, self.dir, sent, shown[nxt], record)
        d = session.create(self.cwd, interactive=True, project=session.project_path(session.info(self.dir)) is not None)
        for name in ("config.json", "prompt.md", "snapshots.json"):
            if (self.dir / name).exists():
                shutil.copy2(self.dir / name, d / name)
        for name in ("images", imagefiles.DIRECTORY, "snapshots.git"):
            if (self.dir / name).is_dir():
                shutil.copytree(self.dir / name, d / name)
        (d / "log").mkdir(exist_ok=True)
        session.copy_journal(self.dir, d)
        rewinds.copy(self.dir, d)
        if n + 1 < len(shown):                             # what came after, taken back as a rewind takes it back
            with open(d / "log" / "journal.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": round(time.time(), 3), "turn": self.agent.meta.get("turn", 0),
                                    "kind": "rewind", "users": n + 1}) + "\n")
        session._atomic_write_json(d / "messages.json", kept)
        (d / ".state").mkdir(exist_ok=True)
        meta = {**self.agent.meta, "status": "idle", "finish_summary": None}
        session._atomic_write_json(d / ".state" / "meta.json", meta)
        copy = Agent(d)                                    # writes the transcript with its hash and last good copy
        copy.log_to_stderr = False
        copy.start()
        copy.items = items
        copy.save_transcript()
        copy.save_meta()
        title = session.info(self.dir).get("title") or "Untitled"
        session.set_title(d, title if title.endswith("(branch)") else f"{title} (branch)")
        return d

    IMAGE_FILE_MAX = 20_000_000

    def reply_image(self, raw: str, turn: str) -> tuple[bytes, str]:
        """Freeze only inline images actually requested by the page, not file previews or Markdown examples."""
        from freehand.server import ApiError
        if not turn.isascii() or not turn.isdecimal() or len(turn) > 16:
            return self.image_file(raw)
        # Each model call has its own journal turn. A later chart can reuse the same temporary filename.
        # Keep these with the blobs copied by a fork, never among the numbered user attachments.
        folder = self.dir / imagefiles.DIRECTORY
        saved = folder / f"reply-{turn}-{hashlib.sha256(raw.encode()).hexdigest()}"
        try:
            if not osutil.is_link(folder) and not osutil.is_link(saved) and saved.is_file():
                return self.image_file(str(saved))
        except (OSError, ApiError):  # A damaged snapshot can be replaced if the original is still there.
            pass
        data, kind = self.image_file(raw)
        try:
            folder.mkdir(mode=0o700, exist_ok=True)
            if osutil.is_link(folder):
                return data, kind
            file = tempfile.NamedTemporaryFile(dir=folder, delete=False)
            try:
                with file:
                    file.write(data)
                osutil.replace(file.name, saved)
            finally:
                Path(file.name).unlink(missing_ok=True)
        except OSError:
            pass  # A read-only session must still display the original image.
        return data, kind

    def image_file(self, raw: str) -> tuple[bytes, str]:
        """An image the model shows in a reply (`![...](path)`): read for the page, but only an image (by its bytes),
        and only from the working directory, its Git worktrees, the session or the temp directories, so a reply
        cannot put an unrelated file of the machine on the page."""
        from freehand.runtime.agent import image_mime
        from freehand.server import ApiError, resolve_reply_file
        try:
            path = resolve_reply_file(self, Path(raw.removeprefix("file://")).expanduser())
        except (ApiError, OSError, RuntimeError, ValueError):
            raise ApiError(404, "No such image here.") from None
        if path.stat().st_size > self.IMAGE_FILE_MAX:
            raise ApiError(413, "The image is too large to show.")
        data = path.read_bytes()
        kind = image_mime(data)
        if not kind:
            raise ApiError(404, "That is not an image.")
        return data, kind

    def context(self) -> dict[str, Any]:
        """The transcript the model edits, item by item, for looking at: nothing here changes it."""
        rows = [item_summary(item) for item in self.agent.items]
        total = sum(r["chars"] for r in rows) or 1
        tokens = self.agent.meta.get("last_context_tokens") or 0
        for r in rows:                               # the API counts tokens for the whole; an item gets its share
            r["tokens"] = round(tokens * r["chars"] / total) if tokens else round(r["chars"] / 4)
        return {"items": rows, "tokens": tokens, "window": self.agent.cfg.get("context_window"),
                "path": str(self.dir / "transcript.json")}

    def move(self, connection: Any, model: Any) -> None:
        """Continue this conversation on *model* of another saved connection."""
        from freehand import connections
        from freehand.workbench import WorkbenchError
        if not isinstance(model, str) or not model:
            raise ControlError("model cannot be set here.")
        try:
            changes, removed = connections.session_route(
                connection, model, Path(self.agent.cfg.get("workdir") or self.cwd),
                self.agent.cfg.get("reasoning_effort"))
            connections.move_session(self.agent, changes, removed)
        except (WorkbenchError, ValueError) as exc:
            raise ControlError(str(exc)) from None
        connections.write_session_route(self.dir / "config.json", changes, removed)
        self.mine()                                  # the move is journaled

    def configure(self, key: str, value: Any, connection: Any = None, *, between_turns: bool = False,
                  remember: bool = True) -> None:
        """Session settings (connection, model, reasoning effort, compaction, etc.). Chosen while the model works,
        they take effect when the turn is over: a turn does not change connection or model halfway. A model of
        another saved *connection* moves this conversation there; the default for new conversations stays what it
        was. With *remember* false (a queued message's own model or effort), new conversations keep their default."""
        if key != "model" or connection == (self.agent.cfg.get("connection_id") or "current"):
            connection = None
        resolved_conn: dict[str, Any] | None = None
        if key == "connection":
            if not isinstance(value, str) or not value:
                raise ControlError("Choose a saved connection.")
            from freehand import connections
            from freehand.workbench import WorkbenchError
            try:
                data = connections.materialize(session.read_settings())
                if value not in data["connections"]:
                    raise ControlError("Connection not found.")
                resolved_conn = connections.resolve_session_config(value, data["connections"][value])
            except session.SettingsError:
                raise ControlError("Freehand settings could not be read.") from None
            except WorkbenchError as exc:
                raise ControlError(str(exc)) from None
        elif key == "reasoning_effort":
            eff = self.effective_cfg()
            model = eff.get("model")
            offered = session.model_efforts(eff, model)
            if value not in offered:
                raise ControlError(f"{model} takes the effort {ui.efforts_text(offered)}." if offered
                                   else f"The reasoning effort of {model} cannot be set.")
        elif key in session.CONVERSATION_DEFAULTS:
            # Older pages used this endpoint to change the current conversation and the user default.
            if type(value) is not bool:
                raise ControlError(f"{key} must be true or false.")
            session.save_setting(key, value)
            self.refresh_conversation_settings()
            return
        elif key == "compaction":
            from freehand.runtime.compaction import validate
            try:
                value = validate(value)
            except ValueError as exc:
                raise ControlError(str(exc)) from None
        elif key != "model" or not isinstance(value, str) or not value:
            raise ControlError(f"{key} cannot be set here.")
        with self.lock:
            if self.busy and not between_turns:
                if key == "connection":
                    # A previously queued model/effort belonged to the outgoing connection.
                    self.pending.pop("model", None)
                    self.pending.pop("reasoning_effort", None)
                    self.pending.pop("connection", None)
                    self.pending["connection_switch"] = value
                    return
                self.pending[key] = value
                if key == "model":                   # the connection belongs to the model chosen last
                    self.pending.pop("connection", None)
                    if connection:
                        self.pending["connection"] = connection
                return
        self.suggestions.cancel()
        if connection:
            self.move(connection, value)
            return
        if key == "connection" and resolved_conn is not None:
            from freehand import connections
            from freehand.runtime import providers
            new_provider = resolved_conn["provider"]
            if new_provider != self.agent.provider.name:
                try:
                    self.agent.switch_api(resolved_conn["model"], new_provider,
                                          **{k: v for k, v in resolved_conn.items() if k not in ("model", "provider")})
                except ValueError as exc:
                    raise ControlError(str(exc)) from None
            stale = (*session.CONNECTION_SETTINGS, "accounts", "model_defaults", "connection_id")
            cfg = json.loads((self.dir / "config.json").read_text(encoding="utf-8"))
            for old_key in stale:
                cfg.pop(old_key, None)
            cfg.update(resolved_conn)
            session._atomic_write_json(self.dir / "config.json", cfg)
            for old_key in stale:
                self.agent.cfg.pop(old_key, None)
            self.agent.cfg.update(resolved_conn)
            if hasattr(self.agent, "_ws_off"):
                self.agent._ws_off = False
            self.mine()                              # a switch of API is journaled
            with session._settings_lock():
                settings = connections.materialize(session.read_settings())
                if value in settings["connections"]:
                    p_cfg = settings["connections"][value]["config"]
                    prov_name = p_cfg.get("provider") or providers.RESPONSES
                    if not p_cfg.get("model") and not session.DEFAULT_MODELS.get(prov_name):
                        p_cfg["model"] = resolved_conn["model"]
                    connections.activate(settings, value)
                    session.write_settings(settings)
            return
        changes: dict[str, Any] = {key: value}
        if key == "model":
            gw = self.agent.cfg.get("gateway")
            route = session.gateway_route(value, gw) if gw else None
            if route and route["provider"] != self.agent.provider.name:
                try:                                 # e.g. GPT -> Claude through one gateway: another transcript format
                    self.agent.switch_api(value, **route)
                except ValueError as exc:
                    raise ControlError(str(exc)) from None
                changes.update(route)
            changes.update(session.model_changes(self.agent.cfg, value))
        cfg = json.loads(osutil.read_text((self.dir / "config.json")))
        cfg.update(changes)
        session._atomic_write_json(self.dir / "config.json", cfg)
        self.agent.cfg.update(changes)
        self.mine()                                  # a switch of API is journaled
        if not remember:
            return
        if key in ("model", "reasoning_effort"):
            session.save_session_setting(self.agent.cfg, key, value)
        else:
            session.save_setting(key, value)
