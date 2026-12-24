"""ACP v1 over newline-delimited JSON-RPC on stdio; no changes to the agent's tools or loop."""
from __future__ import annotations

import base64
import binascii
import contextlib
import json
import math
import os
import queue
import re
import select
import shlex
import shutil
import signal
import sys
import threading
import time
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]

from freehand import __version__, acp_mcp, connections, control, mcp, session, ui, usercommands
from freehand.runtime import osutil
from freehand.runtime.agent import Cancelled, SessionBusy, image_part
from freehand.snapshots import SnapshotError
from freehand.workbench import WorkbenchError

MAX_BYTES = 16 * 1024 * 1024
# ACP clients have no retry countdown UI; fail promptly on multi-minute cooldowns so the client sees the limit.
ACP_MAX_RETRY_AFTER_S = 60.0
DIFF_MAX_CHARS = control.OUTPUT_MAX
TOOL_LOCATIONS_MAX = 10
DIFF_MAX_FILES = 20
DIFF_MAX_FILE_BYTES = 64 * 1024
DIFF_MAX_TOTAL_BYTES = 256 * 1024
LIST_PAGE_SIZE = 50
_SESSION_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_SHELL_OP_CHARS = frozenset("();<>|&")
_BASH_READ_CMDS = frozenset({"cat", "head", "tail", "nl", "wc", "ls", "stat", "file", "tree"})
_BASH_SEARCH_CMDS = frozenset({"rg", "grep", "egrep", "fgrep", "ag"})
_GIT_SEARCH_SUBCMDS = frozenset({"status", "diff", "log", "show", "grep", "ls-files"})
_FIND_DANGEROUS = frozenset({"-exec", "-execdir", "-ok", "-okdir", "-delete",
                             "-fprint", "-fprint0", "-fprintf", "-fls"})
_FD_DANGEROUS = frozenset({"-x", "--exec", "-X", "--exec-batch"})
_SEARCH_VALUE_FLAGS = frozenset({"-e", "--regexp", "-f", "--file", "-m", "--max-count", "-A", "--after-context",
                                 "-B", "--before-context", "-C", "--context", "-g", "--glob", "-t", "--type",
                                 "-T", "--type-not", "--iglob", "--include", "--exclude", "--exclude-dir"})
_FIND_VALUE_FLAGS = frozenset({"-name", "-iname", "-path", "-ipath", "-wholename", "-iwholename", "-regex",
                               "-iregex", "-type", "-maxdepth", "-mindepth", "-size", "-mtime", "-user", "-group"})
USAGE_KEYS = ("input_tokens", "output_tokens", "cached_tokens", "cache_write_tokens", "reasoning_tokens")
LOCAL_COMMANDS: tuple[tuple[str, str, str | None], ...] = (
    ("compact", "Compact conversation context now", None),
    ("undo", "Restore files changed in the last turn", None),
    ("diff", "Show file changes since the last message", "[all | path]"),
    ("status", "Show model, effort, context usage, cost, directory, and MCP servers", None),
    ("usage", "Show session token breakdown and cost", None),
    ("rename", "Give this session a title", "session title"),
    ("skills", "List available skills for this session", None),
    ("mcp", "List configured global and session MCP servers", None),
    ("help", "List available slash commands", None),
)
LOCAL_COMMAND_NAMES = frozenset(name for name, _, _ in LOCAL_COMMANDS)
SAFE_COMPACTION_SKIPS = frozenset({
    "not enough context space to generate a summary",
    "the summary was empty, incomplete, refused, or contained tool calls",
    "the summary would not reduce the context",
    "the transcript changed while summarizing; kept the edit",
})


def classify_error(summary: str, *,
                   fallback: str = "The Freehand turn failed due to an internal error.") -> tuple[int, str]:
    """Map an internal error summary to a safe JSON-RPC (code, message) without echoing provider bodies or secrets."""
    text = (summary or "").strip()
    head, _, detail = text.partition(": ")
    if "GitHub Copilot sign-in was not accepted" in text:
        return -32000, "GitHub Copilot sign-in was not accepted. Run `freehand login copilot` in a terminal."
    if text.startswith("Vertex AI needs Google's sign-in library"):
        return -32000, "Vertex AI sign-in library is missing. Install `freehand-ai[vertex]`."
    if text.startswith(("Not signed in to Google Cloud", "The Google sign-in could not be refreshed")):
        return -32000, ("Google Cloud authentication required. "
                        "Run `gcloud auth application-default login` in a terminal.")
    if text.startswith(("not signed in with ChatGPT", "the ChatGPT sign-in is no longer valid")):
        return -32000, "Authentication required. Run `freehand login` in a terminal first."
    match = re.search(r"\bHTTP (\d{3})\b", head)
    if match:
        status = int(match.group(1))
        if "no credit or quota left" in head or status == 402:
            return -32603, f"The model service reported insufficient credit or quota (HTTP {status})."
        if status == 401:
            return -32000, ("Authentication failed (HTTP 401). "
                            "Check your credentials or run `freehand login` in a terminal.")
        if status == 403:
            return -32603, ("The model service refused the request (HTTP 403). "
                            "Check your account permissions and model access.")
        if status == 404:
            return -32603, "The model or endpoint was not found (HTTP 404). Check the selected model or api_base."
        if status == 413:
            return -32603, "The request was too large for the model service (HTTP 413)."
        if status == 429:
            return -32603, ("The model service rate-limited the request (HTTP 429). "
                            "Retry shortly or check your account limits.")
        if status >= 500:
            return -32603, f"The model service returned a server error (HTTP {status}). Retry shortly."
        if status in (400, 422):
            return -32603, f"The model service rejected the request (HTTP {status})."
        return -32603, f"The model service returned HTTP {status}."
    if "sent a reply that could not be read" in head:
        return -32603, "The model service returned an unreadable response."
    if "returned no assistant text or tool calls" in text:
        return -32603, "The model returned no assistant text or tool calls."
    if head.startswith("No answer from "):
        low = detail.lower()
        if "connection was refused" in low or "nothing is listening" in low:
            return -32603, "Could not connect to the model service (connection refused)."
        if "dns" in low or "could not be found" in low:
            return -32603, "Could not reach the model service (DNS lookup failed)."
        if "did not answer in time" in low or "timed out" in low:
            return -32603, "The model service timed out before completing the response."
        if "connection was cut" in low:
            return -32603, "The connection to the model service was interrupted before the reply finished."
        if "ssl" in low or "certificate" in low:
            return -32603, "TLS/SSL verification failed while connecting to the model service."
        return -32603, "Could not reach the model service. Check your network connection and api_base."
    return -32603, fallback


def safe_usage_limit_message(summary: str) -> str:
    """Describe a usage limit from the harness's own wording, dropping the provider's error body."""
    text = (summary or "").strip()
    if text.startswith("Usage limit reached on your ChatGPT plan"):
        return text  # fixed harness text with the account's usage URL, no provider body
    head = text.partition(": ")[0]
    status = re.search(r"\bHTTP (\d{3})\b", head)
    wait = re.search(r"\bretry after (\d+h(?: \d+m)?|\d+m(?: \d+s)?|\d+s)\b", head)
    what = ("is limiting requests from this account" if "limiting requests" in head
            else "says the account has no credit or quota left")
    info = ", ".join(part for part in (f"HTTP {status.group(1)}" if status else "",
                                        f"retry after {wait.group(1)}" if wait else "") if part)
    return f"Usage limit reached: the model service {what}" + (f" ({info})." if info else ".")


def safe_compaction_note(event: dict[str, Any]) -> str:
    note = str(event.get("note") or ui.compaction_note(event))
    prefix = "Context compaction skipped: "
    if not note.startswith(prefix):
        return note
    reason = note[len(prefix):]
    if reason in SAFE_COMPACTION_SKIPS:
        return note
    _, safe = classify_error(reason, fallback="an internal error occurred.")
    return prefix + safe


class RpcError(Exception):
    def __init__(self, code: int, message: str):
        self.code, self.message = code, message


def string(obj: dict[str, Any], key: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value or "\x00" in value:
        raise RpcError(-32602, f"{key} must be a nonempty string.")
    return value


def _iso_utc(ts: float | None = None) -> str:
    t = time.time() if ts is None else float(ts)
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _encode_list_cursor(updated: float, sid: str) -> str:
    payload = json.dumps({"v": 1, "t": updated, "id": sid}, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")


def _decode_list_cursor(raw: Any) -> tuple[float, str]:
    if not isinstance(raw, str) or not raw or len(raw) > 1024 or not re.fullmatch(r"[A-Za-z0-9_-]+", raw):
        raise RpcError(-32602, "Invalid cursor.")
    padded = raw + "=" * (-len(raw) % 4)
    try:
        data = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
    except (ValueError, binascii.Error, UnicodeDecodeError):
        raise RpcError(-32602, "Invalid cursor.") from None
    if not isinstance(data, dict) or set(data) != {"v", "t", "id"}:
        raise RpcError(-32602, "Invalid cursor.")
    version, updated, sid = data["v"], data["t"], data["id"]
    if (type(version) is not int or version != 1 or type(updated) not in (int, float)
            or not math.isfinite(updated) or not isinstance(sid, str) or not _SESSION_ID_RE.fullmatch(sid)):
        raise RpcError(-32602, "Invalid cursor.")
    return float(updated), sid


def _session_locked(directory: Path) -> bool:
    """Whether another Freehand process holds the session lock on *directory*."""
    if fcntl is None:
        return False
    try:
        fd = os.open(directory / ".state" / "session.lock", os.O_RDONLY)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except OSError:
        return True
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def parse_command(text: str) -> tuple[str, str] | None:
    """Parse a leading `/command [args]` token; ignore filesystem paths such as `/etc/hosts`."""
    stripped = text.strip()
    if not stripped.startswith("/"):
        return None
    parts = stripped.split(None, 1)
    token = parts[0][1:]
    if not token or "/" in token:
        return None
    return token.lower(), (parts[1].strip() if len(parts) > 1 else "")


def _parse_simple_bash(command: Any) -> list[str] | None:
    """Tokenize a single command with no shell operators, command substitution, or newlines."""
    if not isinstance(command, str) or not command.strip():
        return None
    if any(bad in command for bad in ("\n", "\r", "`", "$(", "\x00")):
        return None
    lex = shlex.shlex(command, posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    lex.commenters = ""
    try:
        tokens = list(lex)
    except ValueError:
        return None
    if not tokens or any(tok and all(ch in _SHELL_OP_CHARS for ch in tok) for tok in tokens):
        return None
    return tokens


def _is_sed_readonly(args: list[str]) -> bool:
    quiet = False
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--":
            break
        if tok in ("-f", "--file") or tok.startswith("--file="):
            return False
        if tok in ("-e", "--expression"):
            i += 2
            continue
        if tok.startswith("--expression="):
            i += 1
            continue
        if tok in ("-n", "--quiet", "--silent"):
            quiet = True
        elif tok == "-i" or tok.startswith("-i") or tok == "--in-place" or tok.startswith("--in-place="):
            return False
        elif tok.startswith("-") and not tok.startswith("--") and len(tok) > 1:
            flags = tok[1:]
            if "i" in flags or "f" in flags:
                return False
            if "n" in flags:
                quiet = True
            if flags.endswith("e"):
                i += 1
        i += 1
    return quiet


def _sed_line(script: str) -> int | None:
    match = re.fullmatch(r"\s*(\d+)(?:\s*,\s*(?:\d+|\$))?\s*p(?:\s*;\s*\d+\s*q)?\s*", script)
    if not match:
        return None
    num = int(match.group(1))
    return num if num >= 1 else None


def _tail_line(val: str) -> int | None:
    match = re.fullmatch(r"\+(\d+)", val.strip())
    if not match:
        return None
    num = int(match.group(1))
    return num if num >= 1 else None


def _classify_bash_kind(tokens: list[str]) -> str:
    cmd = tokens[0]
    if not cmd or "/" in cmd:
        return "execute"
    rest = tokens[1:]
    if cmd in _BASH_READ_CMDS:
        return "read"
    if cmd == "sed":
        return "read" if _is_sed_readonly(rest) else "execute"
    if cmd in _BASH_SEARCH_CMDS:
        if cmd == "rg" and any(t == "--pre" or t.startswith("--pre=") for t in rest):
            return "execute"
        return "search"
    if cmd == "fd":
        if any(t in _FD_DANGEROUS or t.startswith(("--exec=", "--exec-batch=")) for t in rest):
            return "execute"
        return "search"
    if cmd == "find":
        return "execute" if any(t in _FIND_DANGEROUS for t in rest) else "search"
    if cmd == "git":
        idx = 0
        while idx < len(rest) and rest[idx] in ("--no-pager", "-P"):
            idx += 1
        if idx < len(rest) and rest[idx] in _GIT_SEARCH_SUBCMDS:
            sub_rest = rest[idx + 1:]
            if any(t == "--output" or t.startswith("--output=") for t in sub_rest):
                return "execute"
            return "search"
    return "execute"


def _resolve_in_workdir(workdir: Path, raw: str, *, require_file: bool) -> Path | None:
    if not raw or raw in (".", "..") or "\x00" in raw:
        return None
    try:
        candidate = Path(raw)
        resolved = (candidate if candidate.is_absolute() else workdir / candidate).resolve()
        resolved.relative_to(workdir)
    except (OSError, ValueError):
        return None
    if resolved == workdir:
        return None
    if require_file and not resolved.is_file():
        return None
    return resolved


def _search_file_args(args: list[str]) -> list[str]:
    """Positional file arguments to grep/rg/ag/git-grep, skipping the search pattern token."""
    out: list[str] = []
    has_pattern = False
    after_dd = False
    i = 0
    while i < len(args):
        tok = args[i]
        if after_dd:
            if not has_pattern:
                has_pattern = True
            else:
                out.append(tok)
        elif tok == "--":
            after_dd = True
        elif tok in ("-e", "--regexp", "-f", "--file"):
            has_pattern = True
            i += 1
        elif tok.startswith(("--regexp=", "--file=")):
            has_pattern = True
        elif tok in _SEARCH_VALUE_FLAGS:
            i += 1
        elif tok.startswith("-") and tok != "-":
            pass
        elif not has_pattern:
            has_pattern = True
        else:
            out.append(tok)
        i += 1
    return out


def _extract_bash_locations(tokens: list[str], cwd: Path | None) -> list[dict[str, Any]]:
    if cwd is None or len(tokens) < 2:
        return []
    try:
        workdir = Path(cwd).resolve()
    except OSError:
        return []
    cmd, args = tokens[0], tokens[1:]
    line: int | None = None
    candidates: list[str] = []
    if cmd == "sed":
        has_script = False
        after_dd = False
        i = 0
        while i < len(args):
            tok = args[i]
            if after_dd:
                candidates.append(tok)
            elif tok == "--":
                after_dd = True
            elif tok in ("-e", "--expression"):
                has_script = True
                if i + 1 < len(args):
                    line = line or _sed_line(args[i + 1])
                    i += 1
            elif tok.startswith("--expression="):
                has_script = True
                line = line or _sed_line(tok.split("=", 1)[1])
            elif tok in ("-f", "--file"):
                has_script = True
                i += 1
            elif tok.startswith("--file="):
                has_script = True
            elif tok.startswith("-") and tok != "-":
                if not tok.startswith("--") and tok.endswith("e") and i + 1 < len(args):
                    has_script = True
                    line = line or _sed_line(args[i + 1])
                    i += 1
            elif not has_script:
                has_script = True
                line = line or _sed_line(tok)
            else:
                candidates.append(tok)
            i += 1
    elif cmd in ("head", "tail"):
        after_dd = False
        i = 0
        while i < len(args):
            tok = args[i]
            if after_dd:
                candidates.append(tok)
            elif tok == "--":
                after_dd = True
            elif tok in ("-n", "-c", "--lines", "--bytes"):
                if cmd == "tail" and tok in ("-n", "--lines") and i + 1 < len(args):
                    line = line or _tail_line(args[i + 1])
                i += 1
            elif cmd == "tail" and tok.startswith("-n") and len(tok) > 2:
                line = line or _tail_line(tok[2:])
            elif cmd == "tail" and tok.startswith("--lines="):
                line = line or _tail_line(tok.split("=", 1)[1])
            elif tok.startswith("-") and tok != "-":
                pass
            else:
                candidates.append(tok)
            i += 1
    elif cmd in _BASH_SEARCH_CMDS:
        candidates = _search_file_args(args)
    elif cmd == "git":
        idx = 0
        while idx < len(args) and args[idx] in ("--no-pager", "-P"):
            idx += 1
        sub = args[idx] if idx < len(args) else ""
        sub_args = args[idx + 1:]
        if sub == "grep":
            candidates = _search_file_args(sub_args)
        else:
            after_dd = False
            for tok in sub_args:
                if after_dd:
                    candidates.append(tok)
                elif tok == "--":
                    after_dd = True
                elif not tok.startswith("-"):
                    candidates.append(tok)
    elif cmd == "find":
        i = 0
        while i < len(args):
            tok = args[i]
            if tok in _FIND_VALUE_FLAGS:
                i += 1
            elif not tok.startswith("-"):
                candidates.append(tok)
            i += 1
    else:
        after_dd = False
        for tok in args:
            if after_dd:
                candidates.append(tok)
            elif tok == "--":
                after_dd = True
            elif not tok.startswith("-"):
                candidates.append(tok)

    locations: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in candidates:
        if len(locations) >= TOOL_LOCATIONS_MAX:
            break
        item_line = line
        resolved = _resolve_in_workdir(workdir, raw, require_file=True)
        if resolved is None:
            match = re.fullmatch(r"(.+):(\d+)(?::\d+)?", raw)
            if match:
                resolved = _resolve_in_workdir(workdir, match.group(1), require_file=True)
                if resolved is not None and int(match.group(2)) >= 1:
                    item_line = int(match.group(2))
        if resolved is None:
            continue
        path_str = str(resolved)
        if path_str in seen:
            continue
        seen.add(path_str)
        loc: dict[str, Any] = {"path": path_str}
        if item_line is not None:
            loc["line"] = item_line
        locations.append(loc)
    return locations


def _inspect_bash(command: Any, cwd: Path | None) -> tuple[str, list[dict[str, Any]]]:
    tokens = _parse_simple_bash(command)
    if tokens is None:
        return "execute", []
    return _classify_bash_kind(tokens), _extract_bash_locations(tokens, cwd)


def _format_omitted(items: list[str], limit: int = 10) -> str:
    shown = ", ".join(items[:limit])
    return f"{shown} and {len(items) - limit} more" if len(items) > limit else shown


def content(blocks: Any) -> tuple[str, list[tuple[str, bytes]]]:
    if not isinstance(blocks, list) or not blocks:
        raise RpcError(-32602, "prompt must be a nonempty list of content blocks.")
    texts, images = [], []
    for block in blocks:
        if not isinstance(block, dict):
            raise RpcError(-32602, "Content blocks must be objects.")
        kind = block.get("type")
        if kind == "text":
            text = block.get("text")
            if not isinstance(text, str):
                raise RpcError(-32602, "Text content must be a string.")
            texts.append(text)
        elif kind == "resource_link":
            texts.append(f"{string(block, 'name')}: {string(block, 'uri')}")
        elif kind in ("image", "resource"):
            resource = block if kind == "image" else block.get("resource")
            if not isinstance(resource, dict):
                raise RpcError(-32602, "resource must be an object.")
            label = "image" if kind == "image" else string(resource, "uri")
            if kind == "resource" and isinstance(resource.get("text"), str):
                texts.append(f"{label}:\n{resource['text']}")
                continue
            try:
                data = base64.b64decode(string(resource, "data" if kind == "image" else "blob"), validate=True)
            except (ValueError, binascii.Error):
                raise RpcError(-32602, "Invalid base64 content.") from None
            mime = resource.get("mimeType", "")
            if isinstance(mime, str) and mime.startswith("image/"):
                part = image_part(data)
                if not part or not part["image_url"].startswith(f"data:{mime};"):
                    raise RpcError(-32602, "Unsupported image format or mismatched MIME type.")
                images.append((label, data))
            elif kind == "resource":
                try:
                    texts.append(f"{label}:\n{data.decode('utf-8')}")
                except UnicodeDecodeError:
                    raise RpcError(-32602, "Binary resources other than images are not supported.") from None
            else:
                raise RpcError(-32602, "Image content requires a supported image MIME type.")
        else:
            raise RpcError(-32602, "Unsupported prompt content type.")
    text = "\n\n".join(texts)
    if len(images) > control.IMAGES_MAX or not (text.strip() or images):
        raise RpcError(-32602, "The prompt is empty or contains too many images (maximum 8).")
    return text, images


class Conversation:
    def __init__(self, ctl: control.Controller, broker: acp_mcp.Broker, write: Callable[[dict], None]):
        self.ctl, self.broker, self.write = ctl, broker, write
        self.lock = threading.RLock()
        self.active = False
        self.cancelled = False
        self.cancel_done = threading.Event()
        self.cancel_done.set()
        self.status = "error"
        self.summary = ""
        self.internal_error = False
        self.not_sent = False               # the turn ended before the prompt was recorded
        self.tool: str | None = None
        self.output = ""
        self.finished: threading.Thread | None = None
        self.switched = False
        self._compaction_noted = False
        self._compacting = False
        ctl.listeners.append(self.event)

    def update(self, **update: Any) -> None:
        self.write({"jsonrpc": "2.0", "method": "session/update",
                    "params": {"sessionId": self.ctl.dir.name, "update": update}})

    def text(self, kind: str, text: str) -> None:
        if text:
            self.update(sessionUpdate=kind, content={"type": "text", "text": text})

    def start_tool(self, event: dict[str, Any]) -> None:
        self.tool = uuid.uuid4().hex
        self.output = ""
        args = event.get("args") or {}
        name = event.get("name", "tool")
        kind = "other"
        locations: list[dict[str, Any]] = []
        if name == "bash":
            command = args.get("command") if isinstance(args, dict) else None
            kind, locations = _inspect_bash(command, getattr(self.ctl, "cwd", None))
        extra = {"locations": locations} if locations else {}
        self.update(sessionUpdate="tool_call", toolCallId=self.tool, title=str(args.get("description") or name),
                    kind=kind, status="in_progress", rawInput=args, **extra)

    def tool_update(self, text: str, status: str, *, raw_output: dict[str, Any] | None = None) -> None:
        if self.tool:
            extra = {"rawOutput": raw_output} if raw_output is not None else {}
            self.update(sessionUpdate="tool_call_update", toolCallId=self.tool, status=status,
                        content=[{"type": "content", "content": {"type": "text", "text": text}}], **extra)

    def emit_changes(self, event: dict[str, Any]) -> None:
        raw_files = event.get("files")
        if not isinstance(raw_files, list) or not raw_files:
            return
        stats: list[dict[str, Any]] = []
        for item in raw_files:
            if not isinstance(item, dict) or not isinstance(item.get("path"), str) or not item["path"]:
                continue
            stats.append({"path": item["path"], "status": str(item.get("status") or "M"),
                          "binary": bool(item.get("binary")), "added": int(item.get("added") or 0),
                          "deleted": int(item.get("deleted") or 0)})
        if not stats:
            return
        cwd = getattr(self.ctl, "cwd", None)
        if cwd is None:
            return
        try:
            workdir = Path(cwd).resolve()
        except OSError:
            return
        abs_paths: dict[str, Path] = {}
        locations: list[dict[str, Any]] = []
        seen_locs: set[str] = set()
        for entry in stats:
            resolved = _resolve_in_workdir(workdir, entry["path"], require_file=False)
            if resolved is None:
                continue
            abs_paths[entry["path"]] = resolved
            path_str = str(resolved)
            if path_str not in seen_locs and len(locations) < DIFF_MAX_FILES:
                seen_locs.add(path_str)
                locations.append({"path": path_str})
        if not abs_paths:
            return
        commit, to = event.get("commit"), event.get("to")
        snaps = getattr(self.ctl, "snaps", None)
        texts: dict[str, tuple[str | None, str]] = {}
        snapshot_unavailable = False
        text_paths = [f["path"] for f in stats if not f["binary"] and f["path"] in abs_paths]
        if text_paths:
            if (snaps is None or getattr(snaps, "disabled", None)
                    or not isinstance(commit, str) or not commit or not isinstance(to, str) or not to):
                snapshot_unavailable = True
            else:
                try:
                    texts = snaps.file_texts(commit, to, text_paths, max_file_bytes=DIFF_MAX_FILE_BYTES,
                                             max_total_bytes=DIFF_MAX_TOTAL_BYTES, max_files=DIFF_MAX_FILES)
                except (SnapshotError, OSError):
                    snapshot_unavailable = True

        content_items: list[dict[str, Any]] = []
        binary_files: list[str] = []
        omitted_files: list[str] = []
        for entry in stats:
            rel = entry["path"]
            if rel not in abs_paths:
                continue
            if rel in texts:
                old_text, new_text = texts[rel]
                content_items.append({"type": "diff", "path": str(abs_paths[rel]),
                                      "oldText": old_text, "newText": new_text})
            elif entry["binary"]:
                binary_files.append(f"{entry['status']} {rel}")
            else:
                omitted_files.append(f"{entry['status']} {rel}")

        notes: list[str] = []
        if binary_files:
            n = len(binary_files)
            notes.append(f"{n} binary file{'s' if n != 1 else ''} omitted: {_format_omitted(binary_files)}")
        if omitted_files:
            n = len(omitted_files)
            reason = ("inline diff unavailable" if snapshot_unavailable
                      else "omitted from inline diff due to size/count limits or non-UTF-8 content")
            notes.append(f"{n} file{'s' if n != 1 else ''} {reason}: {_format_omitted(omitted_files)}")
        if notes:
            content_items.append({"type": "content", "content": {"type": "text", "text": "\n".join(notes)}})

        visible = [f for f in stats if f["path"] in abs_paths]
        title = f"Edited {visible[0]['path']}" if len(visible) == 1 else f"Edited {len(visible)} files"
        extra: dict[str, Any] = {"rawOutput": visible}
        if locations:
            extra["locations"] = locations
        if content_items:
            extra["content"] = content_items
        self.update(sessionUpdate="tool_call", toolCallId=uuid.uuid4().hex, title=title,
                    kind="edit", status="completed", **extra)

    def _meta_usage(self) -> dict[str, int]:
        agent = getattr(self.ctl, "agent", None)
        meta = getattr(agent, "meta", None) or {}
        return {key: int(meta.get(key) or 0) for key in USAGE_KEYS}

    def _turn_usage(self, start: dict[str, int]) -> dict[str, int] | None:
        end = self._meta_usage()
        inp = max(0, end["input_tokens"] - start["input_tokens"])
        out = max(0, end["output_tokens"] - start["output_tokens"])
        cached = max(0, end["cached_tokens"] - start["cached_tokens"])
        written = max(0, end["cache_write_tokens"] - start["cache_write_tokens"])
        thought = max(0, end["reasoning_tokens"] - start["reasoning_tokens"])
        total = inp + out
        if not (total or cached or written or thought):
            return None
        usage: dict[str, int] = {"inputTokens": inp, "outputTokens": out, "totalTokens": total}
        if cached:
            usage["cachedReadTokens"] = cached
        if written:
            usage["cachedWriteTokens"] = written
        if thought:
            usage["thoughtTokens"] = thought
        return usage

    def usage_payload(self) -> dict[str, Any] | None:
        agent = getattr(self.ctl, "agent", None)
        if agent is None:
            return None
        meta = agent.meta
        if not (agent.context_est is not None or meta.get("last_context_tokens") or meta.get("model_calls")
                or meta.get("input_tokens") or meta.get("output_tokens") or meta.get("cost_usd")):
            return None
        used = agent.context_est if agent.context_est is not None else meta.get("last_context_tokens")
        payload: dict[str, Any] = {
            "sessionUpdate": "usage_update",
            "used": max(0, int(used or 0)),
            "size": max(0, int(agent.cfg.get("context_window") or 0)),
        }
        tracked = bool(meta.get("model_calls") or meta.get("input_tokens") or meta.get("output_tokens")
                       or meta.get("cost_usd"))
        if meta.get("cost_known", True) is not False and tracked and meta.get("cost_usd") is not None:
            payload["cost"] = {"amount": round(float(meta["cost_usd"]), 6), "currency": "USD"}
        return payload

    def emit_usage(self) -> None:
        payload = self.usage_payload()
        if payload is not None:
            self.update(**payload)

    def trusted(self) -> bool:
        return self.ctl.agent.cfg.get("project_instructions", True) is not False

    def commands(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for name, desc, hint in LOCAL_COMMANDS:
            entry: dict[str, Any] = {"name": name, "description": desc}
            if hint:
                entry["input"] = {"hint": hint}
            out.append(entry)
        for cmd in usercommands.available(self.ctl.cwd, project=self.trusted(), taken=LOCAL_COMMAND_NAMES):
            out.append({"name": cmd["name"], "description": cmd["description"] or f"Run /{cmd['name']}",
                        "input": {"hint": "optional arguments"}})
        return out

    def emit_commands(self) -> None:
        self.update(sessionUpdate="available_commands_update", availableCommands=self.commands())

    def emit_session_info(self, title: str | None = None, *, updated: float | None = None) -> None:
        info = session.info(self.ctl.dir) if title is None or updated is None else {}
        if title is None:
            title = str(info.get("title") or "").strip()
        if not title:
            return
        if updated is None:
            updated = info.get("updated")
            try:
                updated = max(float(updated or 0), (self.ctl.dir / "session.json").stat().st_mtime)
            except OSError:
                pass
        self.update(sessionUpdate="session_info_update", title=title, updatedAt=_iso_utc(updated))

    def _mcp_lists(self) -> tuple[list[str], list[str]]:
        try:
            bound = acp_mcp.binding(self.ctl.dir)
        except mcp.McpError:
            bound = None
        removed = set(bound.get("removed", [])) if bound else set()
        session_names = (sorted(self.broker.slots) if self.broker is not None
                         else sorted(bound.get("names", [])) if bound else [])
        excluded = set(session_names) | removed
        global_names = sorted(name for name in mcp.servers(session.load_settings()) if name not in excluded)
        return global_names, session_names

    def _safe_diff_path(self, raw: str) -> str:
        raw = raw.strip()
        if not raw:
            return ""
        if "\x00" in raw or raw.startswith(":"):
            raise control.ControlError("Invalid path for /diff.")
        workdir = Path(self.ctl.agent.cfg.get("workdir") or self.ctl.cwd).resolve()
        candidate = Path(raw)
        resolved = (candidate if candidate.is_absolute() else workdir / candidate).resolve()
        try:
            rel = resolved.relative_to(workdir)
        except ValueError:
            raise control.ControlError("Path must be inside the session working directory.") from None
        return "" if str(rel) == "." else rel.as_posix()

    def _cost_label(self) -> str:
        text = ui.cost_text(self.ctl.agent)
        if text:
            return text
        meta = self.ctl.agent.meta
        return "unknown" if meta.get("cost_known") is False else "$0.00"

    def _cmd_status(self) -> str:
        if hasattr(self.ctl.agent, "sync"):
            self.ctl.agent.sync()
        cfg, meta = self._effective_cfg(), self.ctl.agent.meta
        model = str(cfg.get("model") or "")
        effort, offered = self.efforts(model)
        provider = str(cfg.get("provider") or "openai-responses")
        used = self.ctl.agent.context_est if self.ctl.agent.context_est is not None else meta.get("last_context_tokens")
        used_n = max(0, int(used or 0))
        window = int(cfg.get("context_window") or 0)
        context = (f"{used_n:,} / {window:,} tokens ({100 * used_n / window:.0f}%)"
                   if window else f"{used_n:,} tokens")
        global_names, session_names = self._mcp_lists()
        mcp_parts = [*(f"{name} (session)" for name in session_names), *(f"{name} (global)" for name in global_names)]
        info = session.info(self.ctl.dir)
        lines = [f"Session: {self.ctl.dir.name}"]
        if info.get("title"):
            lines.append(f"Title: {info['title']}")
        lines.append(f"Directory: {self.ctl.cwd}")
        model_line = f"{model} · {provider}" if not offered else f"{model} · effort {effort} · {provider}"
        lines.extend([
            f"Model: {model_line}",
            f"Context: {context}",
            f"Cost: {self._cost_label()}",
            f"Project trust: {'trusted' if self.trusted() else 'untrusted'}",
            f"MCP servers: {', '.join(mcp_parts) if mcp_parts else 'none'}",
        ])
        return "\n".join(lines)

    def _cmd_usage(self) -> str:
        if hasattr(self.ctl.agent, "sync"):
            self.ctl.agent.sync()
        cfg, meta = self.ctl.agent.cfg, self.ctl.agent.meta
        inp = int(meta.get("input_tokens") or 0)
        out = int(meta.get("output_tokens") or 0)
        cached = int(meta.get("cached_tokens") or 0)
        written = int(meta.get("cache_write_tokens") or 0)
        thought = int(meta.get("reasoning_tokens") or 0)
        calls = int(meta.get("model_calls") or 0)
        tools = int(meta.get("tool_calls") or 0)
        used = self.ctl.agent.context_est if self.ctl.agent.context_est is not None else meta.get("last_context_tokens")
        used_n = max(0, int(used or 0))
        window = int(cfg.get("context_window") or 0)
        context = (f"{used_n:,} / {window:,} tokens ({100 * used_n / window:.0f}%)"
                   if window else f"{used_n:,} tokens")
        in_detail = []
        if inp and cached:
            in_detail.append(f"{cached:,} cached, {100 * cached / inp:.0f}%")
        if written:
            in_detail.append(f"{written:,} cache write")
        out_detail = [f"{thought:,} reasoning"] if thought else []
        lines = [
            f"Calls: {calls} model call{'s' if calls != 1 else ''} · {tools} tool call{'s' if tools != 1 else ''}",
            f"Context: {context}",
            f"Input tokens: {inp:,}" + (f" ({', '.join(in_detail)})" if in_detail else ""),
            f"Output tokens: {out:,}" + (f" ({', '.join(out_detail)})" if out_detail else ""),
            f"Total tokens: {inp + out:,}",
            f"Cost: {self._cost_label()}",
        ]
        return "\n".join(lines)

    def _cmd_rename(self, arg: str) -> str:
        title = " ".join(arg.split())
        if not title:
            return "Usage: /rename <title>"
        session.set_title(self.ctl.dir, title)
        self.emit_session_info(title)
        return f"Session renamed to: {title}"

    def _cmd_skills(self) -> str:
        trusted = self.trusted()
        found = session.skills(self.ctl.cwd, project=trusted)
        if not found:
            note = " (project skills are disabled because this project is untrusted)" if not trusted else ""
            return f"No skills available for this session{note}."
        lines = ["Available skills:"]
        for skill in found:
            desc = skill["description"] or "a skill"
            lines.append(f"- `/{skill['name']}` — {desc}")
        return "\n".join(lines)

    def _cmd_mcp(self) -> str:
        global_names, session_names = self._mcp_lists()
        if not global_names and not session_names:
            return "No MCP servers configured for this session."
        lines = ["MCP servers:"]
        for name in session_names:
            lines.append(f"- {name} (session)")
        for name in global_names:
            lines.append(f"- {name} (global)")
        return "\n".join(lines)

    def _cmd_diff(self, arg: str) -> str:
        arg = arg.strip()
        every = arg == "all" or arg.startswith("all ")
        raw_path = arg[3:].strip() if every else arg
        try:
            if not every and not raw_path:
                data = self.ctl.changes()
                rel = ""
            else:
                self.ctl._wait_snapshot()
                if self.ctl.snaps.disabled:
                    return str(self.ctl.snaps.disabled)
                entries = self.ctl.snaps.entries()
                if not entries:
                    return "No file checkpoints yet."
                entry = entries[0] if every else entries[-1]
                rel = self._safe_diff_path(raw_path) if raw_path else ""
                try:
                    data = {**self.ctl.snaps.diff(entry["commit"], max_chars=DIFF_MAX_CHARS + 1,
                                                  paths=[rel] if rel else None), "label": entry["label"]}
                except SnapshotError as exc:
                    raise control.ControlError(
                        "The saved checkpoint for these changes could not be read.") from exc
        except control.ControlError as exc:
            return str(exc)
        if data.get("off"):
            return str(data["off"])
        files = data.get("files") or []
        if not files:
            if not self.ctl.snaps.entries():
                return "No file checkpoints yet."
            scope = "the first message" if every else "the last message"
            return f"No file changes since {scope}" + (f" in {rel}." if rel else ".")
        added = sum(int(f.get("added") or 0) for f in files if not f.get("binary"))
        deleted = sum(int(f.get("deleted") or 0) for f in files if not f.get("binary"))
        lines = [f"{len(files)} file{'s' if len(files) != 1 else ''} changed (+{added}/-{deleted}):"]
        for f in files[:200]:
            stat = "binary" if f.get("binary") else f"+{f.get('added', 0)}/-{f.get('deleted', 0)}"
            lines.append(f"- {f.get('status', 'M')} {f['path']} ({stat})")
        if len(files) > 200:
            lines.append(f"- … and {len(files) - 200} more files")
        patch = str(data.get("patch") or "")
        clipped = bool(data.get("cut")) or len(patch) > DIFF_MAX_CHARS
        if patch:
            shown = control.clip(patch, DIFF_MAX_CHARS) if len(patch) > DIFF_MAX_CHARS else patch
            fence = "````" if "```" in shown else "```"
            lines.append(f"\n{fence}diff\n{shown.rstrip(chr(10))}\n{fence}")
        if clipped:
            lines.append("\nDiff truncated; narrow with `/diff <path>`.")
        return "\n".join(lines)

    def _cmd_undo(self) -> str:
        if self.ctl.locked_elsewhere():
            raise RpcError(-32000, "Session is running in another Freehand process.")
        try:
            res = self.ctl.undo()
        except control.ControlError as exc:
            return str(exc)
        files = res.get("files") or []
        if not files:
            return f"No file changes to undo since “{res.get('label', '')}”."
        lines = [f"Restored {len(files)} file{'s' if len(files) != 1 else ''} to before “{res.get('label', '')}”:"]
        for f in files[:200]:
            lines.append(f"- {f['status']} {f['path']}")
        if len(files) > 200:
            lines.append(f"- … and {len(files) - 200} more files")
        return "\n".join(lines)

    def _cmd_help(self) -> str:
        lines = ["Available commands:"]
        for name, desc, hint in LOCAL_COMMANDS:
            usage = f"/{name} {hint}" if hint else f"/{name}"
            lines.append(f"- `{usage}` — {desc}")
        dynamic = usercommands.available(self.ctl.cwd, project=self.trusted(), taken=LOCAL_COMMAND_NAMES)
        if dynamic:
            lines.append("\nSession commands and skills:")
            for cmd in dynamic:
                desc = cmd["description"] or f"Run /{cmd['name']}"
                lines.append(f"- `/{cmd['name']}` — {desc}")
        return "\n".join(lines)

    def _run_local_command(self, cmd: str, arg: str) -> str:
        if cmd == "status":
            return self._cmd_status()
        if cmd == "usage":
            return self._cmd_usage()
        if cmd == "rename":
            return self._cmd_rename(arg)
        if cmd == "skills":
            return self._cmd_skills()
        if cmd == "mcp":
            return self._cmd_mcp()
        if cmd == "diff":
            return self._cmd_diff(arg)
        if cmd == "undo":
            return self._cmd_undo()
        return self._cmd_help()

    def _compact(self, rid: Any, finish: Callable[[Any, dict], None]) -> None:
        with self.ctl.lock:
            with self.lock:
                if self.active:
                    raise RpcError(-32000, "A prompt is already running in this session.")
                if self.ctl.locked_elsewhere():
                    raise RpcError(-32000, "Session is running in another Freehand process.")
                if session.credentials_problem(self.ctl.agent.cfg):
                    raise RpcError(-32000, "Authentication required. Run `freehand login` in a terminal first.")
                if self.ctl.busy:
                    raise RpcError(-32000, "A prompt is already running in this session.")
                self.ctl.invalidate_suggestion()
                self.ctl.agent.reset_cancel()
                self.ctl.stopping = False
                self.ctl.busy = True
                start_usage = self._meta_usage()
                self._compaction_noted = False
                self._compacting = True
                self.active, self.cancelled, self.status, self.summary, self.internal_error, self.not_sent = (
                    True, False, "replied", "", False, False)

        def work() -> None:
            busy_elsewhere = False
            cancelled_exc = False
            error: tuple[int, str] | None = None
            compacted = False
            try:
                with self.ctl.agent._session_lock():
                    if hasattr(self.ctl.agent, "sync"):
                        self.ctl.agent.sync()
                    self.ctl.agent.load_transcript_if_edited(when="between turns")
                    compacted = self.ctl.agent.compact_context(force=True)
            except (Cancelled, KeyboardInterrupt):
                cancelled_exc = True
            except SessionBusy:
                busy_elsewhere = True
            except Exception as exc:  # noqa: BLE001
                error = classify_error(repr(exc))
            finally:
                with self.ctl.lock:
                    self.ctl.mine()
                    self.ctl.busy = False
                    self.ctl.stopping = False
                    self.ctl.apply_pending()
            while True:
                self.cancel_done.wait()
                with self.lock:
                    if not self.cancel_done.is_set():
                        continue
                    if self.switched:
                        self.switched = False
                        self.update(sessionUpdate="config_option_update", configOptions=self.options())
                    usage = self._turn_usage(start_usage)
                    extra = {"usage": usage} if usage else {}
                    if busy_elsewhere:
                        reply: dict[str, Any] = {
                            "error": {"code": -32000,
                                      "message": "Session is running in another Freehand process; "
                                                 "compaction was not run."}}
                    elif cancelled_exc or self.cancelled:
                        reply = {"result": {"stopReason": "cancelled", **extra}}
                    elif error is not None:
                        reply = {"error": {"code": error[0], "message": error[1]}}
                    else:
                        if not compacted and not self._compaction_noted:
                            self.text("agent_message_chunk",
                                      "Nothing to compact yet: the conversation is too short to summarize.")
                        reply = {"result": {"stopReason": "end_turn", **extra}}
                    self._compacting = False
                    self.active = False
                    finish(rid, reply)
                    return

        self.finished = threading.Thread(target=work, name="freehand-acp-compact", daemon=True)
        self.finished.start()

    def event(self, event: dict[str, Any]) -> None:
        with self.lock:
            if getattr(self.ctl, "closed", False):
                return
            kind = event["type"]
            if kind == "title":
                # Background auto_title() finishes after active turns end; still deliver the updated title.
                title = str(event.get("title") or "").strip()
                if title:
                    self.emit_session_info(title)
                return
            if not self.active:
                return
            if kind in ("text", "reasoning"):
                self.text("agent_message_chunk" if kind == "text" else "agent_thought_chunk", event.get("delta", ""))
            elif kind == "user" and (event.get("queued") or event.get("queue_id")):
                self.text("user_message_chunk", str(event.get("text") or ""))
                pictures = event.get("pictures")
                if pictures:
                    for name in pictures:
                        try:
                            data, mime = self.ctl.image_file(str(self.ctl.dir / "images" / name))
                        except Exception:  # noqa: BLE001
                            continue
                        self.update(sessionUpdate="user_message_chunk",
                                    content={"type": "image", "mimeType": mime,
                                             "data": base64.b64encode(data).decode()})
                else:
                    for url in event.get("pics") or []:
                        if isinstance(url, str) and url.startswith("data:") and ";base64," in url:
                            header, b64 = url.split(";base64,", 1)
                            mime = header[len("data:"):]
                            if mime.startswith("image/") and b64:
                                self.update(sessionUpdate="user_message_chunk",
                                            content={"type": "image", "mimeType": mime, "data": b64})
            elif kind in ("retry", "transport_fallback"):
                # ACP chunks cannot be retracted; separate a restarted response from its partial predecessor.
                self.text("agent_message_chunk", "\n\n[Retrying the model request; partial output may repeat.]\n\n")
            elif kind == "compaction_start":
                self.text("agent_message_chunk", "\n\n[Compacting context…]\n\n")
            elif kind in ("compaction", "compaction_failed"):
                self._compaction_noted = True
                self.text("agent_message_chunk", f"\n\n[{safe_compaction_note(event)}]\n\n")
                self.emit_usage()
            elif kind in ("usage", "context_edit"):
                self.emit_usage()
            elif kind == "tool_start":
                self.start_tool(event)
            elif kind == "tool_output" and self.tool:
                self.output = (self.output + event.get("delta", ""))[:control.OUTPUT_MAX]
                self.tool_update(self.output, "in_progress")
            elif kind == "tool_end":
                output = str(event.get("output", ""))
                ok = bool(event.get("ok"))
                status = str(event.get("status") or "")
                self.tool_update(output, "completed" if ok else "failed",
                                 raw_output={"output": output, "ok": ok, "status": status})
                self.tool = None
            elif kind == "changes":
                self.emit_changes(event)
            elif kind == "turn_end":
                self.status = event["status"]
                self.summary = str(event.get("summary") or "")
                self.internal_error = bool(event.get("internal_error"))
                # only a session another process took first ends in an error with the message handed back
                self.not_sent = self.status == "error" and bool(event.get("not_sent"))
                if self.status not in ("replied", "interrupted", "error", "stopped_usage_limit"):
                    self.text("agent_message_chunk", self.summary)

    def _expand_prompt(self, text: str, parsed: tuple[str, str] | None) -> str:
        if parsed:
            cmd, arg = parsed
            candidate = f"/{cmd} {arg}" if arg else f"/{cmd}"
            expanded = usercommands.expand(self.ctl.cwd, candidate, project=self.trusted(),
                                           taken=LOCAL_COMMAND_NAMES)
            if expanded is not None:
                return expanded
        return text

    def _watch_turn(self, rid: Any, start_usage: dict[str, int], finish: Callable[[Any, dict], None],
                    *, outcome: str | None = None) -> None:
        def wait() -> None:
            self.ctl.worker.join()
            while True:
                self.cancel_done.wait()
                with self.lock:
                    if not self.cancel_done.is_set():
                        continue
                    if self.tool:
                        fail_status = "cancelled" if self.cancelled else "failed"
                        self.tool_update(self.output, "failed",
                                         raw_output={"output": self.output, "ok": False, "status": fail_status})
                        self.tool = None
                    if self.switched:
                        self.switched = False
                        self.update(sessionUpdate="config_option_update", configOptions=self.options())
                    reasons = {"replied": "end_turn", "done": "end_turn", "stopped_refusal": "refusal",
                               "stopped_max_turns": "max_turn_requests", "context_full": "max_tokens"}
                    usage = self._turn_usage(start_usage)
                    extra = {"usage": usage} if usage else {}
                    prefix = {"outcome": outcome} if outcome is not None else {}
                    if self.not_sent:
                        # -32000 as for the busy check in prompt(): nothing was recorded, so the client may resend
                        reply = {"error": {"code": -32000, "message": "Session is running in another Freehand "
                                                                      "process; the prompt was not sent."}}
                    elif self.cancelled or self.status == "interrupted":
                        reply = {"result": {**prefix, "stopReason": "cancelled", **extra}}
                    elif self.status in reasons:
                        reply = {"result": {**prefix, "stopReason": reasons[self.status], **extra}}
                    elif self.status == "stopped_usage_limit":
                        reply = {"error": {"code": -32000, "message": safe_usage_limit_message(self.summary),
                                           "data": {"reason": "usage_limit"}}}
                    elif self.status == "stopped_max_cost":
                        reply = {"error": {"code": -32603, "message": self.summary or "Session cost limit reached."}}
                    else:
                        # an unexpected exception's repr may carry anything; never try to classify it
                        code, message = classify_error("" if self.internal_error else self.summary)
                        reply = {"error": {"code": code, "message": message}}
                    self.active = False
                    finish(rid, reply)
                    return

        self.finished = threading.Thread(target=wait, name="freehand-acp-prompt", daemon=True)
        self.finished.start()

    def prompt(self, rid: Any, blocks: Any, finish: Callable[[Any, dict], None]) -> None:
        text, images = content(blocks)
        parsed = parse_command(text)
        if parsed and parsed[0] in LOCAL_COMMAND_NAMES:
            cmd, arg = parsed
            if images:
                raise RpcError(-32602, f"/{cmd} does not accept image attachments.")
            if cmd == "compact":
                self._compact(rid, finish)
                return
            with self.lock:
                if self.active:
                    raise RpcError(-32000, "A prompt is already running in this session.")
                self.active = True
            try:
                reply_text = self._run_local_command(cmd, arg)
                self.text("agent_message_chunk", reply_text)
                finish(rid, {"result": {"stopReason": "end_turn"}})
            finally:
                with self.lock:
                    self.active = False
            return
        with self.lock:
            if self.active:
                raise RpcError(-32000, "A prompt is already running in this session.")
            if session.credentials_problem(self.ctl.agent.cfg):
                raise RpcError(-32000, "Authentication required. Run `freehand login` in a terminal first.")
            if hasattr(self.ctl.agent, "sync"):
                self.ctl.agent.sync()
            start_usage = self._meta_usage()
            self.active, self.cancelled, self.status, self.summary, self.not_sent = True, False, "error", "", False
            self.internal_error = False
        try:
            text = self._expand_prompt(text, parsed)
            self.ctl.send(text, images)
        except Exception:
            with self.lock:
                self.active = False
            raise
        self._watch_turn(rid, start_usage, finish)

    def steering(self, rid: Any, params: dict[str, Any],
                 finish: Callable[[Any, dict], None]) -> dict[str, Any] | None:
        text, images = content(params.get("prompt"))
        meta = params.get("_meta")
        if meta is not None and not isinstance(meta, dict):
            raise RpcError(-32602, "_meta must be an object.")
        raw_steering = meta.get("steering") if isinstance(meta, dict) else None
        if raw_steering is not None and not isinstance(raw_steering, dict):
            raise RpcError(-32602, "_meta.steering must be an object.")
        cfg = raw_steering or {}
        mode = cfg.get("mode", "steer")
        if not isinstance(mode, str) or mode not in ("steer", "queue"):
            raise RpcError(-32602, "_meta.steering.mode must be 'steer' or 'queue'.")
        idle_behavior = cfg.get("idleBehavior", "promptRequired")
        if not isinstance(idle_behavior, str) or idle_behavior not in ("promptRequired", "startNewTurn"):
            raise RpcError(-32602, "_meta.steering.idleBehavior must be 'promptRequired' or 'startNewTurn'.")
        parsed = parse_command(text)
        if parsed and parsed[0] in LOCAL_COMMAND_NAMES:
            raise RpcError(-32602, f"/{parsed[0]} is a local command and must be sent via session/prompt when idle.")
        sent_text = self._expand_prompt(text, parsed)

        action = ""
        start_usage: dict[str, int] = {}
        with self.ctl.lock:
            with self.lock:
                if self.active:
                    if self._compacting:
                        raise RpcError(-32000, "Cannot steer or queue while context compaction is running.")
                    if self.cancelled or self.ctl.stopping:
                        raise RpcError(-32000, "Cannot steer or queue while the active turn is cancelling.")
                    if not self.ctl.busy:
                        raise RpcError(-32000, "The active turn is not accepting mid-turn steering; retry once idle.")
                    action = "queue_running"
                elif self.ctl.busy:
                    raise RpcError(-32000, "A prompt is already running in this session.")
                elif idle_behavior == "promptRequired":
                    return {"outcome": "promptRequired"}
                else:
                    if session.credentials_problem(self.ctl.agent.cfg):
                        raise RpcError(-32000, "Authentication required. Run `freehand login` in a terminal first.")
                    if hasattr(self.ctl.agent, "sync"):
                        self.ctl.agent.sync()
                    start_usage = self._meta_usage()
                    self.active, self.cancelled, self.status, self.summary, self.internal_error, self.not_sent = (
                        True, False, "error", "", False, False)
                    action = "start_new"
            if action == "queue_running":
                # Hold ctl.lock (without conv.lock) across send() so work() cannot consume waiting before we read ID.
                self.ctl.send(sent_text, images, mode=mode)
                queue_id = self.ctl.waiting[-1]["id"] if self.ctl.waiting else None
                outcome = "injected" if mode == "steer" else "queued"
                return {"outcome": outcome, "mode": mode, "queueId": queue_id}

        try:
            self.ctl.send(sent_text, images)
        except Exception:
            with self.lock:
                self.active = False
            raise
        self._watch_turn(rid, start_usage, finish, outcome="startedNewTurn")
        return None

    def unqueue(self, params: dict[str, Any]) -> dict[str, Any]:
        raw_qid = params.get("queueId")
        raw_text = params.get("text")
        if raw_qid is not None and (not isinstance(raw_qid, str) or not raw_qid or "\x00" in raw_qid):
            raise RpcError(-32602, "queueId must be a nonempty string.")
        if raw_text is not None and (not isinstance(raw_text, str) or not raw_text.strip() or "\x00" in raw_text):
            raise RpcError(-32602, "text must be a nonempty string.")
        if raw_qid is None and raw_text is None:
            raise RpcError(-32602, "queueId or text is required.")
        qid = raw_qid or ""
        text = raw_text.strip() if raw_text is not None else ""
        with self.ctl.lock:
            try:
                self.ctl.unqueue(text, queue_id=qid)
            except control.ControlError as exc:
                raise RpcError(-32000, str(exc) or "Queued message not found or already delivered.") from None
            if not qid and self.ctl.buffer and self.ctl.buffer[-1].get("type") == "unqueued":
                qid = str(self.ctl.buffer[-1].get("queue_id") or "")
        result: dict[str, Any] = {"removed": True}
        if qid:
            result["queueId"] = qid
        return result

    def cancel(self) -> None:
        with self.lock:
            if not self.active:
                return
            self.cancelled = True
            self.cancel_done.clear()
        try:
            self.ctl.interrupt()
            self.broker.cancel()
        finally:
            self.cancel_done.set()

    def _effective_cfg(self) -> dict[str, Any]:
        if hasattr(self.ctl, "effective_cfg"):
            return self.ctl.effective_cfg()
        return dict(self.ctl.agent.cfg)

    def _compaction_config(self) -> dict[str, Any]:
        raw = self._effective_cfg().get("compaction")
        return dict(raw) if isinstance(raw, dict) else {}

    def _compaction_enabled(self) -> bool:
        return bool(self._compaction_config().get("enabled", False))

    @staticmethod
    def _same_connection(left: dict[str, Any], right: dict[str, Any]) -> bool:
        if left.get("gateway") != right.get("gateway"):
            return False
        if left.get("gateway"):
            return True
        try:
            return connections.identity(left) == connections.identity(right)
        except ValueError:
            return False

    def connection_choices(
            self, cfg: dict[str, Any] | None = None) -> tuple[str, list[dict[str, Any]], set[str]] | None:
        """Current connection ID, select options, and saved profile IDs when 2+ saved connections exist."""
        try:
            profiles = connections.materialize(session.read_settings())["connections"]
        except (session.SettingsError, WorkbenchError):
            return None
        if len(profiles) < 2:
            return None
        eff = cfg if cfg is not None else self._effective_cfg()
        current: str | None = None
        cid = eff.get("connection_id")
        if isinstance(cid, str) and cid in profiles and self._same_connection(eff, profiles[cid]["config"]):
            current = cid
        else:
            for candidate, profile in profiles.items():
                if self._same_connection(eff, profile["config"]):
                    current = candidate
                    break
        items: list[dict[str, Any]] = []
        for candidate, profile in profiles.items():
            p_cfg = profile["config"]
            name = str(profile.get("name") or "").strip() or connections.label(p_cfg)
            prov = str(p_cfg.get("provider") or "openai-responses")
            default_model = p_cfg.get("model") or session.DEFAULT_MODELS.get(prov)
            desc = f"{prov} · {default_model}" if default_model else prov
            items.append({"value": candidate, "name": name, "description": desc})
        if current is None:
            current = "_session"
            while current in profiles:
                current += "_current"
            prov = str(eff.get("provider") or "openai-responses")
            model = eff.get("model")
            desc = f"{prov} · {model}" if model else prov
            items.insert(0, {"value": current, "name": connections.label(eff), "description": desc})
        return current, items, set(profiles)

    def models(self) -> tuple[str, list[str]]:
        """The model the next turn uses and the models it can switch to: the same list as the /model picker."""
        eff = self._effective_cfg()
        current = str(eff.get("model") or "")
        try:
            listed = [m for m in ui.offered_models(eff) if isinstance(m, str) and m]
        except Exception:  # noqa: BLE001  (no key or no network: the session's own model can still be chosen)
            listed = []
        return current, (listed if current in listed else [current, *listed])

    def efforts(self, model: str) -> tuple[Any, list[str]]:
        eff = self._effective_cfg()
        offered = session.model_efforts(eff, model)
        effort = eff.get("reasoning_effort")
        return session.fit_effort(effort, offered), offered

    def options(self, listed: tuple[str, list[str]] | None = None) -> list[dict[str, Any]]:
        eff = self._effective_cfg()
        current, models = listed or self.models()
        options: list[dict[str, Any]] = []
        conn = self.connection_choices(eff)
        if conn is not None:
            conn_current, conn_items, _ = conn
            options.append({"id": "connection", "name": "Connection", "type": "select",
                            "description": "Saved provider connection used from the next turn, and for new sessions.",
                            "currentValue": conn_current, "options": conn_items})
        options.append({"id": "model", "name": "Model", "category": "model", "type": "select",
                        "description": "Used from the next turn of this session, and for new sessions.",
                        "currentValue": current, "options": [{"value": m, "name": m} for m in models]})
        effort, offered = self.efforts(current)
        if offered:
            options.append({"id": "reasoning_effort", "name": "Reasoning effort", "category": "thought_level",
                            "type": "select", "currentValue": effort,
                            "options": [{"value": e, "name": ui.effort_label(e, offered)} for e in offered]})
        options.append({"id": "compaction", "name": "Compaction", "type": "select",
                        "description": "Automatically summarize older context when nearing the context window.",
                        "currentValue": "auto" if self._compaction_enabled() else "off",
                        "options": [{"value": "off", "name": "Off"}, {"value": "auto", "name": "Auto"}]})
        return options

    def legacy_models(self, listed: tuple[str, list[str]] | None = None) -> dict[str, Any]:
        current, models = listed or self.models()
        return {"currentModelId": current, "availableModels": [{"modelId": m, "name": m} for m in models]}

    def choose(self, key: str, value: Any) -> tuple[str, list[str]] | None:
        """Switch connection, model, effort, or compaction. During a turn the controller keeps it for when the turn is
        over, as in the other interfaces: a turn does not change connection or model halfway, and the turn's end
        reports what was applied."""
        if not isinstance(value, str) or not value:
            raise RpcError(-32602, "value must be a nonempty string.")
        if key == "compaction":
            if value not in ("off", "auto"):
                raise RpcError(-32602, "Compaction must be 'off' or 'auto'.")
            comp = deepcopy(self._compaction_config())
            comp["enabled"] = value == "auto"
            with self.lock:
                self.switched = self.switched or self.active
            try:
                self.ctl.configure("compaction", comp)
            except control.ControlError as exc:
                raise RpcError(-32000, str(exc)) from None
            if self.ctl.pending:
                with self.lock:
                    self.switched = True
            return None
        if key == "connection":
            conn = self.connection_choices()
            if conn is None or value not in {item["value"] for item in conn[1]}:
                raise RpcError(-32602, "Unknown connection.")
            if value not in conn[2]:
                # Unsaved current session entry (e.g. CLI override): re-selecting it is a no-op.
                return None
            with self.lock:
                self.switched = self.switched or self.active
            try:
                self.ctl.configure("connection", value)
            except control.ControlError as exc:
                raise RpcError(-32000, str(exc)) from None
            if self.ctl.pending:
                with self.lock:
                    self.switched = True
            return None
        listed = self.models()
        if key == "model" and value not in listed[1]:
            raise RpcError(-32602, "Unknown model for this session.")
        if key == "reasoning_effort" and value not in self.efforts(listed[0])[1]:
            raise RpcError(-32602, "Unsupported reasoning effort for the selected model.")
        # Not under self.lock: the controller emits events to self.event while it holds its own lock.
        with self.lock:
            self.switched = self.switched or self.active
        try:
            self.ctl.configure(key, value)
        except control.ControlError as exc:
            raise RpcError(-32000, str(exc)) from None
        if self.ctl.pending:
            with self.lock:
                self.switched = True
        return str(self._effective_cfg().get("model") or ""), listed[1]

    def replay(self) -> None:
        for event in control.history(self.ctl.dir):
            kind = event["type"]
            if kind in ("user", "assistant", "thought"):
                self.text({"user": "user_message_chunk", "assistant": "agent_message_chunk",
                           "thought": "agent_thought_chunk"}[kind], event.get("text", ""))
                for name in event.get("pictures", []):
                    data, mime = self.ctl.image_file(str(self.ctl.dir / "images" / name))
                    self.update(sessionUpdate="user_message_chunk", content={"type": "image", "mimeType": mime,
                                                                            "data": base64.b64encode(data).decode()})
            elif kind == "tool":
                self.start_tool(event)
                output = str(event.get("output", ""))
                ok = bool(event.get("ok"))
                status = str(event.get("status") or "")
                self.tool_update(output, "completed" if ok else "failed",
                                 raw_output={"output": output, "ok": ok, "status": status})
                self.tool = None
            elif kind == "changes":
                self.emit_changes(event)
            elif kind == "compaction":
                note = safe_compaction_note(event)
                if note:
                    self.text("agent_message_chunk", f"\n\n[{note}]\n\n")
        self.emit_usage()

    def close(self) -> None:
        self.cancel()
        with self.lock:
            self.ctl.closed = True
        self.ctl.suggestions.cancel()
        if self.ctl.tail:
            self.ctl.tail.set()
        if self.finished:
            self.finished.join(10)
        self.broker.close()
        with self.ctl.lock:
            with contextlib.suppress(ValueError):
                self.ctl.listeners.remove(self.event)


class Server:
    def __init__(self, write: Callable[[dict], None], overrides: dict[str, Any] | None = None):
        self.write, self.overrides = write, overrides or {}
        self.initialized = False
        self.sessions: dict[str, Conversation] = {}
        self.pending: set[Any] = set()
        self.lock = threading.Lock()

    def finish(self, rid: Any, reply: dict[str, Any]) -> None:
        with self.lock:
            self.write({"jsonrpc": "2.0", "id": rid, **reply})
            self.pending.discard(rid)

    def receive(self, raw: bytes) -> None:
        try:
            msg = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self.write({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
            return
        if (not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str)
                or ("id" in msg and type(msg["id"]) not in (int, str, type(None)))):
            self.write({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid request"}})
            return
        method, rid = msg["method"], msg.get("id")
        notification = "id" not in msg
        if notification and method != "session/cancel":
            return
        if not notification:
            with self.lock:
                if rid in self.pending:
                    # Do not send a second response bearing the id of the still-running request.
                    self.write({"jsonrpc": "2.0", "id": None,
                                "error": {"code": -32600, "message": "Duplicate outstanding request id"}})
                    return
                self.pending.add(rid)
        try:
            params = msg.get("params", {})
            if not isinstance(params, dict):
                raise RpcError(-32602, "params must be an object.")
            result = self.dispatch(method, params, rid)
            if result is None:
                return
            reply = {"result": result}
        except RpcError as exc:
            reply = {"error": {"code": exc.code, "message": exc.message}}
        except ValueError:
            reply = {"error": {"code": -32602, "message": "Invalid session or MCP configuration."}}
        except control.ControlError:
            reply = {"error": {"code": -32000, "message": "Session is busy or unavailable."}}
        except Exception:
            # Client MCP values and provider errors may carry secrets. Protocol diagnostics must not echo them.
            reply = {"error": {"code": -32603, "message": "Freehand could not complete the request."}}
        if not notification:
            self.finish(rid, reply)
            if method in ("session/new", "session/load", "session/resume", "session/fork") and "result" in reply:
                sid = (reply["result"].get("sessionId") if method in ("session/new", "session/fork")
                       else params.get("sessionId"))
                conv = self.sessions.get(sid) if isinstance(sid, str) else None
                if conv is not None:
                    conv.emit_commands()
                    if method in ("session/resume", "session/fork"):
                        conv.emit_usage()
                    if method in ("session/load", "session/resume", "session/fork"):
                        conv.emit_session_info()

    def dispatch(self, method: str, params: dict[str, Any], rid: Any) -> dict[str, Any] | None:
        if method == "initialize":
            if self.initialized:
                raise RpcError(-32600, "Already initialized.")
            if type(params.get("protocolVersion")) is not int or params["protocolVersion"] < 1:
                raise RpcError(-32602, "protocolVersion must be a positive integer.")
            if not isinstance(params.get("clientCapabilities", {}), dict):
                raise RpcError(-32602, "clientCapabilities must be an object.")
            self.initialized = True
            steering = {"supported": True, "modes": ["steer", "queue"], "unqueue": True}
            return {"protocolVersion": 1, "agentInfo": {"name": "freehand", "version": __version__},
                    "agentCapabilities": {"loadSession": True,
                                          "promptCapabilities": {"image": True, "embeddedContext": True},
                                          "mcpCapabilities": {"http": True, "sse": False},
                                          "sessionCapabilities": {"fork": {}, "list": {}, "resume": {}, "close": {}},
                                          "_meta": {"steering": dict(steering)}},
                    "authMethods": [],
                    "_meta": {"steering": dict(steering)}}
        if not self.initialized:
            raise RpcError(-32600, "Initialize the connection first.")
        if method == "session/list":
            return self.list_sessions(params)
        if method in ("session/new", "session/load", "session/resume", "session/fork"):
            return self.open(params, mode=method.split("/", 1)[1])
        if method not in ("session/prompt", "session/cancel", "session/close",
                          "session/set_config_option", "session/set_model",
                          "_session/steering", "_session/unqueue"):
            raise RpcError(-32601, "Method not found")
        sid = string(params, "sessionId")
        conv = self.sessions.get(sid)
        if conv is None:
            raise RpcError(-32602, "Unknown sessionId; create or load the session first.")
        if method == "session/cancel":
            conv.cancel()
        elif method == "session/close":
            conv.close()
            del self.sessions[sid]
        elif method == "session/set_config_option":
            key = string(params, "configId")
            if (key not in ("connection", "model", "reasoning_effort", "compaction")
                    or params.get("type", "select") == "boolean"):
                raise RpcError(-32602, "Unknown or unsupported configId.")
            return {"configOptions": conv.options(conv.choose(key, params.get("value")))}
        elif method == "session/set_model":
            # The unstable models API, removed from the schema in favour of config options; older clients use it.
            listed = conv.choose("model", string(params, "modelId"))
            conv.update(sessionUpdate="config_option_update", configOptions=conv.options(listed))
        elif method == "_session/steering":
            return conv.steering(rid, params, self.finish)
        elif method == "_session/unqueue":
            return conv.unqueue(params)
        else:
            conv.prompt(rid, params.get("prompt"), self.finish)
            return None
        return {}

    def list_sessions(self, params: dict[str, Any]) -> dict[str, Any]:
        target_cwd: Path | None = None
        raw_cwd = params.get("cwd")
        if raw_cwd is not None:
            if not isinstance(raw_cwd, str) or not raw_cwd or "\x00" in raw_cwd:
                raise RpcError(-32602, "cwd must be a nonempty absolute path.")
            cwd_path = Path(raw_cwd)
            if not cwd_path.is_absolute():
                raise RpcError(-32602, "cwd must be an absolute path.")
            try:
                target_cwd = cwd_path.resolve()
            except OSError:
                raise RpcError(-32602, "cwd must be a valid absolute path.") from None
        raw_cursor = params.get("cursor")
        after = _decode_list_cursor(raw_cursor) if raw_cursor is not None else None
        root = session.sessions_dir()
        if not root.is_dir():
            return {"sessions": []}
        try:
            candidates = list(root.iterdir())
        except OSError:
            return {"sessions": []}
        rows: list[tuple[float, str, dict[str, Any]]] = []
        for entry in candidates:
            sid = entry.name
            if not _SESSION_ID_RE.fullmatch(sid):
                continue
            try:
                if entry.is_symlink() or not entry.is_dir():
                    continue
                cfg_path = entry / "config.json"
                sess_path = entry / "session.json"
                if (cfg_path.is_symlink() or not cfg_path.is_file()
                        or sess_path.is_symlink() or not sess_path.is_file()):
                    continue
                config = json.loads(cfg_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(config, dict):
                continue
            raw_workdir = config.get("workdir")
            if not isinstance(raw_workdir, str) or not raw_workdir or "\x00" in raw_workdir:
                continue
            workdir_path = Path(raw_workdir)
            if not workdir_path.is_absolute():
                continue
            try:
                session_cwd = workdir_path.resolve()
            except OSError:
                continue
            if target_cwd is not None and session_cwd != target_cwd:
                continue
            try:
                info = session.info(entry)
            except (OSError, ValueError):
                continue
            if not info or info.get("archived"):
                continue
            updated = float(info.get("updated") or 0.0)
            with contextlib.suppress(OSError):
                updated = max(updated, sess_path.stat().st_mtime)
            item: dict[str, Any] = {
                "sessionId": sid,
                "cwd": str(session_cwd),
                "updatedAt": _iso_utc(updated),
            }
            raw_title = info.get("title")
            title = raw_title.strip() if isinstance(raw_title, str) else ""
            if title:
                item["title"] = title
            rows.append((updated, sid, item))
        rows.sort(key=lambda row: (row[0], row[1]), reverse=True)
        if after is not None:
            rows = [row for row in rows if (row[0], row[1]) < after]
        page_size = max(1, int(LIST_PAGE_SIZE))
        page = rows[:page_size]
        result: dict[str, Any] = {"sessions": [row[2] for row in page]}
        if len(rows) > page_size:
            last_updated, last_sid, _ = page[-1]
            result["nextCursor"] = _encode_list_cursor(last_updated, last_sid)
        return result

    def open(self, params: dict[str, Any], *, mode: str) -> dict[str, Any]:
        replacing = mode in ("load", "resume") and params.get("sessionId") in self.sessions
        if len(self.sessions) >= 64 and not replacing:
            raise RpcError(-32001, "Too many open sessions; start another ACP connection.")
        cwd = Path(string(params, "cwd"))
        if not cwd.is_absolute() or not cwd.is_dir():
            raise RpcError(-32602, "cwd must be an existing absolute directory.")
        cwd = cwd.resolve()
        raw_mcp = ([] if mode in ("fork", "resume") and params.get("mcpServers") is None
                   else params.get("mcpServers"))
        specs = acp_mcp.validate(raw_mcp, cwd)
        if mode == "new":
            directory = session.create(cwd, interactive=True, overrides=self.overrides)
        else:
            sid = string(params, "sessionId")
            if not _SESSION_ID_RE.fullmatch(sid):
                raise RpcError(-32602, "Invalid sessionId.")
            source = session.sessions_dir() / sid
            if source.is_symlink() or not (source / "config.json").is_file():
                raise RpcError(-32602, "Session not found.")
            config = json.loads(osutil.read_text(source / "config.json"))
            if not isinstance(config, dict) or not isinstance(config.get("workdir"), str):
                raise ValueError("Invalid session config.")
            if mode in ("load", "resume"):
                if Path(config["workdir"]).resolve() != cwd:
                    raise RpcError(-32602, "cwd does not match the saved session directory.")
                old = self.sessions.get(sid)
                if old:
                    if old.active or old.ctl.busy:
                        raise RpcError(-32000, f"Cannot {mode} a session while a prompt is running.")
                    if old.ctl.locked_elsewhere():
                        raise RpcError(-32000, "Session is running in another Freehand process.")
                    old.close()
                    del self.sessions[sid]
                elif _session_locked(source):
                    raise RpcError(-32000, "Session is running in another Freehand process.")
                directory = source
            else:
                old = self.sessions.get(sid)
                if old:
                    if old.active or old.ctl.busy:
                        raise RpcError(-32000, "Cannot fork a session while a prompt is running.")
                    if old.ctl.locked_elsewhere():
                        raise RpcError(-32000, "Session is running in another Freehand process.")
                    old.ctl._wait_snapshot()
                elif _session_locked(source):
                    raise RpcError(-32000, "Session is running in another Freehand process.")
                directory = session.fork(source, cwd=cwd)
        try:
            broker = acp_mcp.Broker(directory, specs)
        except Exception:
            if mode == "fork":
                shutil.rmtree(directory, ignore_errors=True)
            raise
        try:
            ctl = control.Controller(directory, cwd)
            if ctl.locked_elsewhere():
                ctl.closed = True
                raise RpcError(-32000, "Session is running in another Freehand process.")
            ctl.agent.max_retry_after_s = ACP_MAX_RETRY_AFTER_S
            known = acp_mcp.servers(session.load_settings(), directory)
            names = [name for name, spec in known.items() if not spec.get("_acp_removed")]
            ctl.mcp_names = names
            if mode != "new" and not ctl.fresh:
                ctl.mcp_refresh = ("<context>\nMCP connections have been refreshed for this session. "
                                   "The current server list replaces the earlier list.\n"
                                   + (mcp.note(names, session.own_command() + " mcp") if names else "No MCP servers.")
                                   + "\n</context>")
            conv = Conversation(ctl, broker, self.write)
            if mode == "load":
                conv.replay()
            self.sessions[directory.name] = conv
        except Exception:
            if "ctl" in locals():
                ctl.closed = True
                ctl.suggestions.cancel()
            broker.close()
            if mode == "fork":
                shutil.rmtree(directory, ignore_errors=True)
            raise
        listed = conv.models()
        setup = {"configOptions": conv.options(listed), "models": conv.legacy_models(listed)}
        return {"sessionId": directory.name, **setup} if mode in ("new", "fork") else setup

    def close(self) -> None:
        convs = list(self.sessions.values())
        for conv in convs:
            conv.cancel()
        for conv in convs:
            conv.close()
        self.sessions.clear()


class Stdio:
    """Bounded output: memory stays bounded however slowly the client reads, and a client that stops reading holds up a
    sender (and with it a cancellation) for at most STALL_S, after which it counts as gone."""
    STALL_S = 5                      # how long the client may leave one message unread before it counts as gone

    def __init__(self):
        self.queue: queue.Queue[bytes] = queue.Queue(maxsize=128)
        self.stopped = threading.Event()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.write, name="freehand-acp-stdout", daemon=True)
        self.thread.start()

    def send(self, msg: dict[str, Any]) -> None:
        if self.stopped.is_set():
            return
        data = (json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8")
        # A burst, such as the replay of a long session on session/load, outruns the writer even while the client
        # reads: wait for room. write() decides when the client has stopped reading, and sets stopped then.
        while not self.stopped.is_set():
            with contextlib.suppress(queue.Full):
                self.queue.put(data, timeout=.1)
                return

    def write(self) -> None:
        fd = sys.stdout.fileno()
        os.set_blocking(fd, False)
        try:
            while not self.stopped.is_set():
                try:
                    data = memoryview(self.queue.get(timeout=.1))
                except queue.Empty:
                    if self.done.is_set():
                        return
                    continue
                deadline = time.monotonic() + self.STALL_S
                while data and not self.stopped.is_set():
                    if time.monotonic() > deadline:
                        self.stopped.set()
                        break
                    if select.select([], [fd], [], .1)[1]:
                        try:
                            data = data[os.write(fd, data):]
                        except BlockingIOError:
                            continue
        except OSError:
            pass
        finally:
            self.stopped.set()                 # however the writer ends, no sender is left waiting for room


def run(overrides: dict[str, Any] | None = None) -> int:
    wire = Stdio()
    server = Server(wire.send, overrides)
    buffer = b""
    previous = signal.getsignal(signal.SIGTERM)

    def stop(*_: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        fd = sys.stdin.fileno()
        while not wire.stopped.is_set():
            if not select.select([fd], [], [], .1)[0]:
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            buffer += chunk
            while b"\n" in buffer:
                raw, buffer = buffer.split(b"\n", 1)
                if len(raw) > MAX_BYTES:
                    raise RpcError(-32600, "ACP message exceeds 16 MiB.")
                server.receive(raw)
            if len(buffer) > MAX_BYTES:
                raise RpcError(-32600, "ACP message exceeds 16 MiB.")
    except RpcError as exc:
        wire.send({"jsonrpc": "2.0", "id": None, "error": {"code": exc.code, "message": exc.message}})
    except (KeyboardInterrupt, BrokenPipeError):
        pass
    finally:
        with contextlib.suppress(KeyboardInterrupt):
            server.close()
        wire.done.set()
        wire.thread.join(6)
        signal.signal(signal.SIGTERM, previous)
    return 0
