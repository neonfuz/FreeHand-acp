"""ACP is tested through its real stdio entry point, with offline providers and MCP servers."""
from __future__ import annotations

import base64
import json
import os
import queue
import subprocess
import sys
import threading
import time

import pytest

from fakes import FakeResponses, call, say
from freehand import export, session
from freehand.runtime.agent import Agent

pytestmark = pytest.mark.skipif(os.name == "nt", reason="ACP is not available on Windows yet")


class Peer:
    def __init__(self):
        env = {k: v for k, v in os.environ.items()
               if not any(s in k for s in ("TOKEN", "API_KEY", "SECRET", "FREEHAND_SESSION"))}
        env["ACP_TEST_KEY"] = "offline-test"
        self.proc = subprocess.Popen([sys.executable, "-m", "freehand", "acp"], env=env,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.inbox = queue.Queue()
        self.seen = []
        self.n = 0
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        for line in self.proc.stdout:
            try:
                self.inbox.put(json.loads(line))
            except ValueError:
                self.inbox.put({"invalid_stdout": line.decode(errors="replace")})
        self.inbox.put({"eof": True})

    def send(self, method, params=None, *, notification=False):
        self.n += 1
        msg = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if not notification:
            msg["id"] = self.n
        self.proc.stdin.write((json.dumps(msg) + "\n").encode())
        self.proc.stdin.flush()
        return self.n

    def until(self, predicate, timeout=15):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            msg = self.inbox.get(timeout=max(.01, deadline - time.monotonic()))
            self.seen.append(msg)
            assert not msg.get("invalid_stdout"), msg
            assert not msg.get("eof"), self.proc.stderr.read().decode()
            if predicate(msg):
                return msg
        raise AssertionError("ACP response did not arrive")

    def response(self, rid):
        return self.until(lambda m: m.get("id") == rid)

    def request(self, method, params=None):
        msg = self.response(self.send(method, params))
        assert "error" not in msg, msg
        return msg["result"]

    def initialize(self):
        return self.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})

    def new(self, cwd, servers=None):
        return self.request("session/new", {"cwd": str(cwd), "mcpServers": servers or []})["sessionId"]

    def prompt(self, sid, text):
        return self.send("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": text}]})

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
                raise AssertionError("ACP did not stop on EOF")
        err = self.proc.stderr.read().decode()
        assert "Traceback" not in err, err
        assert self.proc.returncode == 0, err


@pytest.fixture
def peers():
    made = []

    def make():
        peer = Peer()
        made.append(peer)
        return peer

    yield make
    for peer in made:
        peer.close()


def configure(srv):
    session.write_settings({"api_base": srv.url, "provider": "openai-responses", "api_key_env": "ACP_TEST_KEY",
                            "model": "offline", "session_titles": "off"})


def updates(peer, kind):
    return [m["params"]["update"] for m in peer.seen if m.get("method") == "session/update"
            and m["params"]["update"]["sessionUpdate"] == kind]


def test_initialize_validation_and_stdout(peers, tmp_path):
    peer = peers()
    early = peer.response(peer.send("session/new", {"cwd": str(tmp_path), "mcpServers": []}))
    assert early["error"]["code"] == -32600
    hello = peer.initialize()
    assert hello["protocolVersion"] == 1
    assert hello["agentCapabilities"]["loadSession"]
    assert hello["agentCapabilities"]["mcpCapabilities"] == {"http": True, "sse": False}
    assert hello["agentCapabilities"]["sessionCapabilities"] == {"fork": {}, "list": {}, "resume": {}, "close": {}}
    expected_steering = {"supported": True, "modes": ["steer", "queue"], "unqueue": True}
    assert hello["agentCapabilities"]["_meta"]["steering"] == expected_steering
    assert hello["_meta"]["steering"] == expected_steering
    try:
        from acp.schema import InitializeResponse
    except ImportError:
        pass
    else:
        InitializeResponse.model_validate(hello)
    assert peer.response(peer.send("not/a/method"))["error"]["code"] == -32601
    for params in ({"cwd": ".", "mcpServers": []}, {"cwd": str(tmp_path), "mcpServers": [{}]}):
        assert peer.response(peer.send("session/new", params))["error"]["code"] == -32602
    sid = peer.new(tmp_path)
    assert (session.sessions_dir() / sid / "config.json").is_file()
    assert not json.loads((session.sessions_dir() / sid / "config.json").read_text())["project_instructions"]


def test_prompt_bash_stream_and_reload(peers, tmp_path):
    srv = FakeResponses([[call("bash", 1, command="printf acp-demo > result.txt; printf running")],
                         [say("Done ✓")], [say("Resumed")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        result = peer.response(peer.prompt(sid, "write a file"))["result"]
        assert result["stopReason"] == "end_turn"
        assert result["usage"] == {"inputTokens": 2001, "outputTokens": 100, "totalTokens": 2101,
                                   "cachedReadTokens": 1800, "thoughtTokens": 40}
        assert (tmp_path / "result.txt").read_text() == "acp-demo"
        assert "Done ✓" in "".join(u["content"]["text"] for u in updates(peer, "agent_message_chunk"))
        starts = updates(peer, "tool_call")
        ends = updates(peer, "tool_call_update")
        assert starts[0]["kind"] == "execute"
        assert ends[-1]["toolCallId"] == starts[0]["toolCallId"] and ends[-1]["status"] == "completed"
        peer.close()
        resumed = peers()
        resumed.initialize()
        resumed.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        assert updates(resumed, "user_message_chunk") and updates(resumed, "tool_call")
        assert len(srv.requests) == 2
        assert resumed.response(resumed.prompt(sid, "continue"))["result"]["stopReason"] == "end_turn"
        assert len(srv.requests) == 3
    finally:
        srv.close()


def test_cancel_running_command_and_continue(peers, tmp_path):
    command = "echo $$ > command.pid; printf started; sleep 20; touch should-not-exist"
    srv = FakeResponses([[call("bash", 1, command=command)], [say("Again")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        rid = peer.prompt(sid, "wait")
        peer.until(lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate") == "tool_call")
        peer.until(lambda m: any(c.get("content", {}).get("text") == "started"
                                 for c in m.get("params", {}).get("update", {}).get("content", [])
                                 if isinstance(c, dict)))
        pid = int((tmp_path / "command.pid").read_text())
        os.kill(pid, 0)
        busy = peer.response(peer.prompt(sid, "must not steer"))
        assert "error" in busy
        peer.send("session/cancel", {"sessionId": sid}, notification=True)
        assert peer.response(rid)["result"]["stopReason"] == "cancelled"
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        assert not (tmp_path / "should-not-exist").exists()
        assert peer.response(peer.prompt(sid, "continue"))["result"]["stopReason"] == "end_turn"
    finally:
        srv.close()


def test_session_mcp_stdio_is_real_private_and_literal(peers, tmp_path, monkeypatch):
    import shlex
    from test_mcp import STDIO_SERVER
    script = tmp_path / "mcp.py"
    script.write_text(STDIO_SERVER)
    # The host's literal ${...} must not be expanded using the agent's environment.
    monkeypatch.setenv("LOCAL_VALUE", "must-not-expand")
    command = session.own_command() + ' mcp call host echo ' + shlex.quote('{"text": "from ACP"}')
    srv = FakeResponses([[call("bash", 1, command=command)], [say("Called host")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path, [{"name": "host", "command": sys.executable, "args": [str(script)],
                                   "env": [{"name": "FAKE_TOKEN", "value": "${LOCAL_VALUE}"}]}])
        assert peer.response(peer.prompt(sid, "use host"))["result"]["stopReason"] == "end_turn"
        output = next(i["output"] for i in srv.requests[1]["input"] if i.get("type") == "function_call_output")
        assert "from ACP | roots: -32601 | token: ${LOCAL_VALUE}" in output
        initial = srv.requests[0]["input"][0]["content"][0]["text"]
        assert "\n- host\n" in initial and "FAKE_TOKEN" not in initial
        assert [t["name"] for t in srv.requests[0]["tools"]] == ["bash"]
        directory = session.sessions_dir() / sid
        assert "FAKE_TOKEN" not in (directory / "config.json").read_text()
        assert "FAKE_TOKEN" not in (directory / ".state/acp-mcp.json").read_text()
        assert "mcp_servers" not in session.load_settings()
        peer.close()
        env = {**os.environ, "FREEHAND_SESSION": str(directory)}
        result = subprocess.run([sys.executable, "-m", "freehand", "mcp", "tools", "host"],
                                env=env, capture_output=True, timeout=5)
        assert result.returncode == 1 and b"reconnect" in result.stderr
    finally:
        srv.close()


def test_image_and_embedded_context_survive_reload(peers, tmp_path):
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
    srv = FakeResponses([[say("Saw context")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        blocks = [{"type": "image", "mimeType": "image/png", "data": png},
                  {"type": "resource", "resource": {"uri": "file:///demo.py", "text": "print('demo')"}},
                  {"type": "resource_link", "uri": "file:///reference.md", "name": "reference"}]
        peer.request("session/prompt", {"sessionId": sid, "prompt": blocks})
        parts = srv.requests[0]["input"][0]["content"]
        assert any(p["type"] == "input_image" for p in parts)
        assert "print('demo')" in parts[0]["text"] and "file:///reference.md" in parts[0]["text"]
        peer.close()
        peer = peers()
        peer.initialize()
        peer.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        assert any(u["content"].get("data") == png for u in updates(peer, "user_message_chunk"))
    finally:
        srv.close()


def test_load_replays_original_images_with_each_message(peers, tmp_path):
    d = session.create(tmp_path, interactive=True)
    agent = Agent(d)
    images = [b"\x89PNG\r\n\x1a\n" + bytes([i]) * 32 for i in range(4)]
    for data in images:
        export.store_image(d, data)
    (d / "images" / "0001.png").unlink()
    agent.journal("user", text="First", images=2, ts=1)
    agent.journal("user", text="Discarded", images=1, ts=1)
    agent.journal("rewind", users=1)
    agent.journal("user", text="Replacement", images=1, ts=1)

    peer = peers()
    peer.initialize()
    peer.request("session/load", {"sessionId": d.name, "cwd": str(tmp_path), "mcpServers": []})
    chunks = [u["content"] for u in updates(peer, "user_message_chunk")]
    assert [c["text"] if c["type"] == "text" else base64.b64decode(c["data"]) for c in chunks] == [
        "First", images[1], "Replacement", images[3]]


def test_load_refreshes_only_session_mcp_names(peers, tmp_path):
    srv = FakeResponses([[say("First")], [say("Second")], [say("Third")]])
    configure(srv)
    before = session.settings_path().read_bytes()
    spec = {"name": "old", "command": sys.executable, "args": ["-c", "pass"], "env": []}
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path, [spec])
        peer.response(peer.prompt(sid, "one"))
        peer.request("session/load", {"sessionId": sid, "cwd": str(tmp_path),
                                      "mcpServers": [{**spec, "name": "new"}]})
        peer.response(peer.prompt(sid, "two"))
        latest = [i for i in srv.requests[1]["input"] if i.get("role") == "user"][-1]["content"][0]["text"]
        assert "\n- new\n" in latest and "\n- old\n" not in latest and latest.endswith("two")
        peer.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        peer.response(peer.prompt(sid, "three"))
        latest = [i for i in srv.requests[2]["input"] if i.get("role") == "user"][-1]["content"][0]["text"]
        assert "No MCP servers." in latest and latest.endswith("three")
        assert session.settings_path().read_bytes() == before
    finally:
        srv.close()


def test_load_replays_a_history_longer_than_the_output_queue(peers, tmp_path):
    peer = peers()
    peer.initialize()
    sid = peer.new(tmp_path)
    peer.close()
    turns = 150                      # 300 replayed messages, more than the 128 the output queue holds at once
    with open(session.sessions_dir() / sid / "log" / "journal.jsonl", "a", encoding="utf-8") as f:
        for n in range(turns):
            f.write(json.dumps({"kind": "user", "text": f"question {n}"}) + "\n")
            f.write(json.dumps({"kind": "assistant", "text": f"answer {n}"}) + "\n")
    resumed = peers()
    resumed.initialize()
    assert "configOptions" in resumed.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
    asked = [u["content"]["text"] for u in updates(resumed, "user_message_chunk")]
    answered = [u["content"]["text"] for u in updates(resumed, "agent_message_chunk")]
    assert asked == [f"question {n}" for n in range(turns)]
    assert answered == [f"answer {n}" for n in range(turns)]


def test_prompt_rejects_bad_content_and_load_rejects_traversal(peers, tmp_path):
    peer = peers()
    peer.initialize()
    sid = peer.new(tmp_path)
    for blocks in ([], [{"type": "audio", "data": "AA==", "mimeType": "audio/wav"}],
                   [{"type": "image", "data": "not base64", "mimeType": "image/png"}],
                   [{"type": "text", "text": 1}], [{"type": "resource", "resource": {}}]):
        reply = peer.response(peer.send("session/prompt", {"sessionId": sid, "prompt": blocks}))
        assert reply["error"]["code"] == -32602
    for bad in ("../elsewhere", "..", "/tmp", "not-found"):
        reply = peer.response(peer.send("session/load", {"sessionId": bad, "cwd": str(tmp_path), "mcpServers": []}))
        assert reply["error"]["code"] == -32602
    reply = peer.response(peer.send("session/load", {"sessionId": sid, "cwd": "/tmp", "mcpServers": []}))
    assert reply["error"]["code"] == -32602
    assert peer.response(peer.prompt(sid, "no credentials"))["error"]["code"] == -32000


def test_cancel_model_wait_and_stream_then_continue(peers, tmp_path, monkeypatch):
    import fakes
    original = fakes.stream_events
    entered, release = threading.Event(), threading.Event()
    count = 0

    def streaming(resp):
        nonlocal count
        count += 1
        for event in original(resp):
            yield event
            if count == 1 and event["type"] == "response.output_text.delta":
                entered.set()
                release.wait(5)

    monkeypatch.setattr(fakes, "stream_events", streaming)
    srv = FakeResponses([[say("partial")], [say("complete")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        rid = peer.prompt(sid, "stream")
        assert entered.wait(3)
        peer.until(lambda m: m.get("params", {}).get("update", {}).get("content", {}).get("text") == "partial")
        peer.send("session/cancel", {"sessionId": sid}, notification=True)
        assert peer.response(rid)["result"]["stopReason"] == "cancelled"
        release.set()
        assert peer.response(peer.prompt(sid, "again"))["result"]["stopReason"] == "end_turn"
    finally:
        release.set()
        srv.close()


def test_eof_during_a_command_stops_it(peers, tmp_path):
    srv = FakeResponses([[call("bash", 1, command="sleep 20; touch should-not-exist")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        peer.prompt(sid, "wait")
        peer.until(lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate") == "tool_call")
        peer.close()
        assert not (tmp_path / "should-not-exist").exists()
    finally:
        srv.close()


def test_two_prompts_run_concurrently_with_distinct_cwds_and_mcp(peers, tmp_path):
    from test_acp_mcp import http_server
    barrier = threading.Barrier(2)
    command = session.own_command() + ' mcp call host echo "{}"; pwd > cwd.txt'

    def first(_):
        barrier.wait(4)
        return [call("bash", 1, command=command)]

    left, right = FakeResponses([first, [say("left finished")]]), FakeResponses([first, [say("right finished")]])
    a, b = tmp_path / "left", tmp_path / "right"
    a.mkdir()
    b.mkdir()
    try:
        peer = peers()
        peer.initialize()
        with http_server("left-only") as (spec1, _, _, _), http_server("right-only") as (spec2, _, _, _):
            configure(left)
            sid1 = peer.new(a, [spec1])
            configure(right)
            sid2 = peer.new(b, [spec2])
            r1, r2 = peer.prompt(sid1, "left"), peer.prompt(sid2, "right")
            pending = {r1, r2}
            while pending:
                msg = peer.until(lambda m: m.get("id") in pending)
                assert msg["result"]["stopReason"] == "end_turn"
                pending.remove(msg["id"])
            for provider, word, folder in ((left, "left-only", a), (right, "right-only", b)):
                output = next(i["output"] for i in provider.requests[1]["input"]
                              if i.get("type") == "function_call_output")
                assert word in output
                assert (folder / "cwd.txt").read_text().strip() == str(folder)
            assert {m["params"]["sessionId"] for m in peer.seen if m.get("method") == "session/update"} == {sid1, sid2}
    finally:
        left.close()
        right.close()


def test_bad_json_notifications_and_large_frame(peers):
    peer = peers()
    peer.proc.stdin.write(b'{bad json}\n[]\n')
    peer.proc.stdin.flush()
    assert peer.until(lambda m: m.get("error", {}).get("code") == -32700)["id"] is None
    assert peer.until(lambda m: m.get("error", {}).get("code") == -32600)["id"] is None
    peer.initialize()
    peer.send("unknown/notification", notification=True)
    peer.send("session/cancel", {"sessionId": "not-found"}, notification=True)
    before = len(peer.seen)
    assert peer.response(peer.send("unknown/request"))["error"]["code"] == -32601
    assert len(peer.seen) == before + 1
    peer.proc.stdin.write(b" " * (16 * 1024 * 1024 + 1))
    peer.proc.stdin.flush()
    assert peer.until(lambda m: m.get("error", {}).get("code") == -32600)["id"] is None
    peer.close()


def test_cancel_while_waiting_for_model_response(peers, tmp_path):
    entered, release = threading.Event(), threading.Event()

    def wait(_):
        entered.set()
        release.wait(5)
        return [say("late")]

    srv = FakeResponses([wait, [say("continued")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        rid = peer.prompt(sid, "wait for model")
        assert entered.wait(3)
        peer.send("session/cancel", {"sessionId": sid}, notification=True)
        assert peer.response(rid)["result"]["stopReason"] == "cancelled"
        release.set()
        assert peer.response(peer.prompt(sid, "continue"))["result"]["stopReason"] == "end_turn"
    finally:
        release.set()
        srv.close()


def test_a_client_that_does_not_read_stdout_cannot_hold_the_agent_open():
    env = {k: v for k, v in os.environ.items()
           if not any(s in k for s in ("TOKEN", "API_KEY", "SECRET", "FREEHAND_SESSION"))}
    proc = subprocess.Popen([sys.executable, "-m", "freehand", "acp"], env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        payload = b'{"jsonrpc":"2.0","id":1,"method":"unknown"}\n' * 2000
        try:
            proc.stdin.write(payload)
            proc.stdin.flush()
        except BrokenPipeError:
            pass
        assert proc.wait(8) == 0
        assert b"Traceback" not in proc.stderr.read()
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()


def test_a_prompt_another_process_took_first_is_reported_as_not_sent(tmp_path):
    import fcntl
    from freehand import acp, control
    srv = FakeResponses([[say("sent the second time")]])
    configure(srv)
    out = []
    server = acp.Server(out.append)

    def ask(rid, method, params):
        server.receive(json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}).encode())
        deadline = time.monotonic() + 10
        while not any(m.get("id") == rid for m in out):
            assert time.monotonic() < deadline, "ACP response did not arrive"
            time.sleep(.01)
        return next(m for m in out if m.get("id") == rid)

    try:
        ask(1, "initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        sid = ask(2, "session/new", {"cwd": str(tmp_path), "mcpServers": []})["result"]["sessionId"]
        ctl = server.sessions[sid].ctl
        work = ctl.work

        def taken_first(*args):
            # another Freehand process takes the session after send() found it free and before the turn locks it
            ctl.work = work
            with open(ctl.dir / ".state" / "session.lock", "a+") as elsewhere:
                fcntl.flock(elsewhere, fcntl.LOCK_EX | fcntl.LOCK_NB)
                work(*args)

        ctl.work = taken_first
        prompt = {"sessionId": sid, "prompt": [{"type": "text", "text": "never recorded"}]}
        error = ask(3, "session/prompt", prompt)["error"]
        assert error["code"] == -32000 and "not sent" in error["message"]
        assert not srv.requests
        assert [e for e in control.history(ctl.dir) if e["type"] == "user"] == []
        ctl.worker.join(5)
        assert ask(4, "session/prompt", prompt)["result"]["stopReason"] == "end_turn"
        assert [e["text"] for e in control.history(ctl.dir) if e["type"] == "user"] == ["never recorded"]
    finally:
        server.close()
        srv.close()


def test_a_sender_waiting_for_room_is_released_when_the_client_stops_reading(monkeypatch):
    from freehand import acp
    read_end, write_end = os.pipe()                    # a client that never reads: the pipe fills, then nothing moves
    monkeypatch.setattr(sys, "stdout", os.fdopen(write_end, "w"))
    monkeypatch.setattr(acp.Stdio, "STALL_S", .3)
    wire = acp.Stdio()
    # far more than the pipe and the queue hold; in a thread, so that a sender left waiting fails the test, not hangs it
    sender = threading.Thread(target=lambda: [wire.send({"n": n, "text": "x" * 1000}) for n in range(1000)],
                              daemon=True)
    try:
        sender.start()
        sender.join(3)
        assert not sender.is_alive() and wire.stopped.is_set()
    finally:
        wire.done.set()
        wire.thread.join(2)
        os.close(read_end)
        sys.stdout.close()


@pytest.mark.parametrize("event", ["retry", "transport_fallback"])
def test_retry_notice_separates_repeated_partial_text_without_echoing_errors(tmp_path, event):
    from types import SimpleNamespace
    from freehand.acp import Conversation
    messages = []
    ctl = SimpleNamespace(dir=tmp_path, listeners=[])
    conv = Conversation(ctl, None, messages.append)
    conv.active = True
    conv.event({"type": "text", "delta": "partial"})
    conv.event({"type": event, "error": "private-provider-credential", "message": "private-provider-credential"})
    conv.event({"type": "text", "delta": "replacement"})
    text = "".join(m["params"]["update"]["content"]["text"] for m in messages)
    assert "retry" in text.lower() and "private-provider-credential" not in text
    assert text.startswith("partial") and text.endswith("replacement")


def options(result):
    return {o["id"]: o for o in result["configOptions"]}


def saved_model(sid):
    return json.loads((session.sessions_dir() / sid / "config.json").read_text())["model"]


def test_model_selection_lists_switches_persists_and_rejects_unknown_ids(peers, tmp_path):
    srv = FakeResponses([[say("first")], [say("second")], [say("after load")]])
    srv.models = ["offline", "offline-large"]
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        made = peer.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
        sid = made["sessionId"]
        model = options(made)["model"]
        assert model["category"] == "model" and model["type"] == "select" and model["currentValue"] == "offline"
        assert model["options"] == [{"value": "offline", "name": "offline"},
                                    {"value": "offline-large", "name": "offline-large"}]
        assert options(made)["reasoning_effort"]["category"] == "thought_level"
        assert made["models"] == {"currentModelId": "offline", "availableModels": [
            {"modelId": "offline", "name": "offline"}, {"modelId": "offline-large", "name": "offline-large"}]}

        set_option = {"sessionId": sid, "configId": "model", "value": "offline-large"}
        changed = peer.request("session/set_config_option", set_option)
        assert options(changed)["model"]["currentValue"] == "offline-large"
        assert saved_model(sid) == "offline-large"
        changed = peer.request("session/set_config_option", {"sessionId": sid, "configId": "reasoning_effort",
                                                             "value": "low"})
        assert options(changed)["reasoning_effort"]["currentValue"] == "low"
        assert peer.response(peer.prompt(sid, "hi"))["result"]["stopReason"] == "end_turn"
        assert srv.requests[-1]["model"] == "offline-large"
        assert srv.requests[-1]["reasoning"]["effort"] == "low"

        assert peer.request("session/set_model", {"sessionId": sid, "modelId": "offline"}) == {}
        assert options(updates(peer, "config_option_update")[-1])["model"]["currentValue"] == "offline"
        for method, params in (
                ("session/set_model", {"sessionId": sid, "modelId": "no-such-model"}),
                ("session/set_model", {"sessionId": sid}),
                ("session/set_config_option", {**set_option, "value": "no-such-model"}),
                ("session/set_config_option", {**set_option, "value": True, "type": "boolean"}),
                ("session/set_config_option", {**set_option, "configId": "mode"}),
                ("session/set_config_option", {**set_option, "configId": "reasoning_effort", "value": "huge"}),
                ("session/set_model", {"sessionId": "unknown", "modelId": "offline"})):
            assert peer.response(peer.send(method, params))["error"]["code"] == -32602, (method, params)
        assert saved_model(sid) == "offline"
        assert peer.response(peer.prompt(sid, "again"))["result"]["stopReason"] == "end_turn"
        assert srv.requests[-1]["model"] == "offline"
        peer.request("session/set_model", {"sessionId": sid, "modelId": "offline-large"})
        peer.close()

        resumed = peers()
        resumed.initialize()
        loaded = resumed.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        assert options(loaded)["model"]["currentValue"] == "offline-large"
        assert options(loaded)["reasoning_effort"]["currentValue"] == "low"
        assert loaded["models"]["currentModelId"] == "offline-large"
        assert resumed.response(resumed.prompt(sid, "resume"))["result"]["stopReason"] == "end_turn"
        assert srv.requests[-1]["model"] == "offline-large"
    finally:
        srv.close()


def test_model_switch_during_a_prompt_applies_to_the_next_turn(peers, tmp_path):
    srv = FakeResponses([[call("bash", 1, command="sleep 1; printf slept")], [say("done")], [say("next")]])
    srv.models = ["offline", "offline-large"]
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        running = peer.prompt(sid, "run")
        peer.until(lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate") == "tool_call")
        changed = peer.request("session/set_config_option", {"sessionId": sid, "configId": "model",
                                                             "value": "offline-large"})
        assert options(changed)["model"]["currentValue"] == "offline-large"
        assert saved_model(sid) == "offline"          # not halfway through the turn
        assert peer.response(running)["result"]["stopReason"] == "end_turn"
        assert [r["model"] for r in srv.requests] == ["offline", "offline"]
        assert options(updates(peer, "config_option_update")[-1])["model"]["currentValue"] == "offline-large"
        assert saved_model(sid) == "offline-large"
        assert peer.response(peer.prompt(sid, "next"))["result"]["stopReason"] == "end_turn"
        assert srv.requests[-1]["model"] == "offline-large"
    finally:
        srv.close()


def test_model_list_falls_back_to_the_session_model_when_the_service_lists_none(peers, tmp_path):
    srv = FakeResponses([])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        made = peer.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
        assert options(made)["model"]["options"] == [{"value": "offline", "name": "offline"}]
        assert made["models"]["availableModels"] == [{"modelId": "offline", "name": "offline"}]
        reply = peer.response(peer.send("session/set_model", {"sessionId": made["sessionId"], "modelId": "other"}))
        assert reply["error"]["code"] == -32602
        assert peer.request("session/set_model", {"sessionId": made["sessionId"], "modelId": "offline"}) == {}
    finally:
        srv.close()


def configure_with(srv, **extra):
    session.write_settings({"api_base": srv.url, "provider": "openai-responses", "api_key_env": "ACP_TEST_KEY",
                            "model": "offline", "session_titles": "off", **extra})


def test_usage_updates_during_turn_per_turn_deltas_and_load(peers, tmp_path):
    srv = FakeResponses([[call("bash", 1, command="printf ok")], [say("turn one")], [say("turn two")]])
    configure_with(srv, model="gpt-6-sol", context_window=128000)
    try:
        peer = peers()
        peer.initialize()
        empty_sid = peer.new(tmp_path)
        sid = peer.new(tmp_path)

        r1 = peer.response(peer.prompt(sid, "first"))["result"]
        assert r1 == {"stopReason": "end_turn",
                      "usage": {"inputTokens": 2001, "outputTokens": 100, "totalTokens": 2101,
                                "cachedReadTokens": 1800, "thoughtTokens": 40}}
        seen = updates(peer, "usage_update")
        assert len(seen) == 2
        assert seen[0]["used"] == 1000 and seen[0]["size"] == 128000
        assert seen[1]["used"] == 1001 and seen[1]["size"] == 128000
        assert seen[0]["cost"]["currency"] == "USD" and seen[0]["cost"]["amount"] > 0
        assert seen[1]["cost"]["amount"] > seen[0]["cost"]["amount"]

        r2 = peer.response(peer.prompt(sid, "second"))["result"]
        assert r2 == {"stopReason": "end_turn",
                      "usage": {"inputTokens": 1002, "outputTokens": 50, "totalTokens": 1052,
                                "cachedReadTokens": 900, "thoughtTokens": 20}}
        seen = updates(peer, "usage_update")
        assert len(seen) == 3 and seen[2]["used"] == 1002
        final_cost = seen[2]["cost"]["amount"]
        assert final_cost > seen[1]["cost"]["amount"]
        peer.close()

        resumed = peers()
        resumed.initialize()
        resumed.request("session/load", {"sessionId": empty_sid, "cwd": str(tmp_path), "mcpServers": []})
        assert updates(resumed, "usage_update") == []
        resumed.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        loaded = updates(resumed, "usage_update")
        assert loaded == [{"sessionUpdate": "usage_update", "used": 1002, "size": 128000,
                           "cost": {"amount": final_cost, "currency": "USD"}}]
    finally:
        srv.close()


def test_usage_update_omits_unknown_cost_and_handles_cancel_without_usage(peers, tmp_path):
    entered, release = threading.Event(), threading.Event()

    def block(_):
        entered.set()
        release.wait(5)
        return [say("late")]

    srv = FakeResponses([[say("no pricing")], block])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        assert peer.response(peer.prompt(sid, "hi"))["result"]["stopReason"] == "end_turn"
        assert updates(peer, "usage_update") == [{"sessionUpdate": "usage_update", "used": 1000, "size": 0}]

        rid = peer.prompt(sid, "cancel before usage")
        assert entered.wait(3)
        peer.send("session/cancel", {"sessionId": sid}, notification=True)
        assert peer.response(rid)["result"] == {"stopReason": "cancelled"}
        release.set()
    finally:
        release.set()
        srv.close()


def test_turn_usage_includes_cache_write_and_transcript_edit_emits_usage_update(tmp_path):
    from types import SimpleNamespace
    from freehand.acp import Conversation
    messages = []
    meta = {"input_tokens": 100, "output_tokens": 20, "cached_tokens": 10, "cache_write_tokens": 5,
            "reasoning_tokens": 0, "last_context_tokens": 100, "model_calls": 1, "cost_usd": 0.01, "cost_known": True}
    agent = SimpleNamespace(meta=meta, cfg={"context_window": 32000}, context_est=None)
    conv = Conversation(SimpleNamespace(dir=tmp_path, listeners=[], agent=agent), None, messages.append)
    start = conv._meta_usage()
    meta.update(input_tokens=600, output_tokens=70, cached_tokens=210, cache_write_tokens=105, reasoning_tokens=15)
    assert conv._turn_usage(start) == {"inputTokens": 500, "outputTokens": 50, "totalTokens": 550,
                                       "cachedReadTokens": 200, "cachedWriteTokens": 100, "thoughtTokens": 15}
    conv.active = True
    agent.context_est = 420
    conv.event({"type": "context_edit", "note": "600 → ≈420 tokens (-30%)"})
    assert messages[-1]["params"]["update"] == {"sessionUpdate": "usage_update", "used": 420, "size": 32000,
                                                "cost": {"amount": 0.01, "currency": "USD"}}


def test_compaction_emits_notices_post_compaction_usage_and_replays_on_load(peers, tmp_path):
    big = "x" * 12000
    srv = FakeResponses([[say("old progress\n" + "y" * 6000)],
                         [say("compact summary")],
                         [say("after compaction")]])
    configure_with(srv, model="gpt-6-sol", context_window=64000,
                   compaction={"enabled": True, "threshold_tokens": 1500, "keep_recent_tokens": 100})
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        assert peer.response(peer.prompt(sid, "old request\n" + big))["result"]["stopReason"] == "end_turn"
        before_updates = len(updates(peer, "usage_update"))
        before_chunks = len(updates(peer, "agent_message_chunk"))

        r2 = peer.response(peer.prompt(sid, "recent request\n" + "z" * 400))["result"]
        assert r2["stopReason"] == "end_turn"
        # Turn 2 ran both the compaction summary call and the continuation call.
        assert r2["usage"]["inputTokens"] == 1001 + 1002
        new_text = "".join(u["content"]["text"] for u in updates(peer, "agent_message_chunk")[before_chunks:])
        assert "[Compacting context…]" in new_text
        assert "[Context compacted:" in new_text
        assert "after compaction" in new_text
        turn2_usage = updates(peer, "usage_update")[before_updates:]
        # First update comes from compaction (post-compaction estimate), second from the continuation model call.
        assert len(turn2_usage) == 2
        assert turn2_usage[0]["size"] == 64000 and turn2_usage[0]["used"] > 0 and turn2_usage[0]["used"] != 1001
        assert turn2_usage[1]["used"] == 1002 and turn2_usage[1]["cost"]["amount"] > 0
        peer.close()

        resumed = peers()
        resumed.initialize()
        resumed.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        replayed = "".join(u["content"]["text"] for u in updates(resumed, "agent_message_chunk"))
        assert "[Context compacted:" in replayed
        assert updates(resumed, "usage_update")[-1]["used"] == 1002
    finally:
        srv.close()


def test_compaction_failed_notice_is_sanitized_live_and_on_replay(tmp_path):
    from types import SimpleNamespace
    from freehand import acp
    messages = []
    meta = {"input_tokens": 500, "output_tokens": 20, "last_context_tokens": 500, "model_calls": 1,
            "cost_usd": 0.0, "cost_known": False}
    agent = SimpleNamespace(meta=meta, cfg={"context_window": 16000}, context_est=None)
    conv = acp.Conversation(SimpleNamespace(dir=tmp_path, listeners=[], agent=agent), None, messages.append)
    conv.active = True
    conv.event({"type": "compaction_failed", "error": "the summary would not reduce the context"})
    conv.event({"type": "compaction_failed",
                "error": "gw.internal is failing (HTTP 500): Bearer sk-secret-999 https://private-mcp.local/x"})
    texts = [m["params"]["update"]["content"]["text"] for m in messages
             if m["params"]["update"]["sessionUpdate"] == "agent_message_chunk"]
    assert "[Context compaction skipped: the summary would not reduce the context]" in texts[0]
    assert "HTTP 500" in texts[1]
    assert "sk-secret-999" not in texts[1] and "private-mcp.local" not in texts[1] and "gw.internal" not in texts[1]
    assert any(m["params"]["update"]["sessionUpdate"] == "usage_update" for m in messages)


def test_usage_limit_cost_limit_and_sanitized_error_classification(peers, tmp_path):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from fakes import SERVER_POLL_INTERVAL, send_json
    from freehand import acp
    responses = [
        (429, {"error": {"code": "subscription_sharing_usage_limit_exceeded", "message": "limit"}}),
        (401, {"error": {"code": "invalid_api_key",
                         "message": "Invalid key sk-secret-401 Authorization: Bearer tok https://mcp.private/v1"}}),
        (404, {"error": {"code": "model_not_found", "message": "No model secret-url https://mcp.private/v2"}}),
        (500, {"error": {"message": "Upstream x-api-key: sk-secret-500 failed"}}),
    ]

    class ErrorHandler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(n)
            status, payload = responses.pop(0)
            send_json(self, status, payload)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), ErrorHandler)
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": SERVER_POLL_INTERVAL}, daemon=True).start()
    try:
        session.write_settings({"api_base": url, "provider": "openai-responses", "api_key_env": "ACP_TEST_KEY",
                                "model": "offline", "session_titles": "off", "request_max_retries": 0,
                                "stream_max_retries": 0})
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)

        limit = peer.response(peer.prompt(sid, "hit usage limit"))["error"]
        assert "Usage limit reached" in limit["message"] and "chatgpt.com" in limit["message"]
        assert limit["code"] == -32000 and limit["data"] == {"reason": "usage_limit"}

        unauth = peer.response(peer.prompt(sid, "bad key"))["error"]
        assert unauth["code"] == -32000 and "401" in unauth["message"] and "freehand login" in unauth["message"]
        assert "sk-secret-401" not in unauth["message"] and "mcp.private" not in unauth["message"]
        assert "Bearer" not in unauth["message"]

        missing = peer.response(peer.prompt(sid, "missing model"))["error"]
        assert missing["code"] == -32603 and "404" in missing["message"]
        assert "mcp.private" not in missing["message"]

        server_err = peer.response(peer.prompt(sid, "server error"))["error"]
        assert server_err["code"] == -32603 and "500" in server_err["message"]
        assert "sk-secret-500" not in server_err["message"] and "x-api-key" not in server_err["message"]
        peer.close()

        # Verify stopped_max_cost returns its actionable summary rather than a generic fallback.
        srv = FakeResponses([[say("expensive")]])
        try:
            configure_with(srv, model="gpt-6-sol")
            peer = peers()
            peer.initialize()
            cost_sid = peer.new(tmp_path)
            cfg_path = session.sessions_dir() / cost_sid / "config.json"
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg["max_cost_usd"] = 0.0001
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            peer.request("session/load", {"sessionId": cost_sid, "cwd": str(tmp_path), "mcpServers": []})
            assert peer.response(peer.prompt(cost_sid, "first"))["result"]["stopReason"] == "end_turn"
            capped = peer.response(peer.prompt(cost_sid, "second"))["error"]
            assert capped["code"] == -32603 and "max_cost_usd" in capped["message"]
            peer.close()
        finally:
            srv.close()

        # Verify classify_error covers remaining categories without ever echoing raw bodies or secrets.
        for raw, want_code, want_word in (
            ("api.openai.com says the account has no credit or quota left (HTTP 402): sk-leak", -32603, "quota"),
            ("api.openai.com refused the request (HTTP 403): Bearer secret", -32603, "403"),
            ("The request is too large for api.openai.com (HTTP 413): https://priv.local/x", -32603, "413"),
            ("api.openai.com is limiting requests from this account (HTTP 429): Bearer secret", -32603, "429"),
            ("api.openai.com answered HTTP 400: Authorization: Bearer secret", -32603, "400"),
            ("api.openai.com sent a reply that could not be read: secret-body", -32603, "unreadable"),
            ("No answer from 127.0.0.1: nothing is listening at 127.0.0.1:9999 (the connection was refused)",
             -32603, "refused"),
            ("No answer from priv.internal: the service's address could not be found (DNS)", -32603, "dns"),
            ("No answer from priv.internal: the service did not answer in time", -32603, "timed out"),
            ("not signed in with ChatGPT; run `freehand login`", -32000, "freehand login"),
            ("RuntimeError('Bearer sk-secret https://private-mcp.local/secret')", -32603, "internal error"),
        ):
            code, msg = acp.classify_error(raw)
            assert code == want_code and want_word in msg.lower(), (raw, code, msg)
            for secret in ("sk-leak", "sk-secret", "Bearer", "secret-body", "priv.local", "priv.internal",
                           "private-mcp.local", "127.0.0.1:9999"):
                assert secret not in msg, (raw, msg)
    finally:
        httpd.shutdown()
        httpd.server_close()


def prompt_text(peer, sid, text):
    before = len(updates(peer, "agent_message_chunk"))
    reply = peer.response(peer.prompt(sid, text))
    chunks = "".join(u["content"]["text"] for u in updates(peer, "agent_message_chunk")[before:])
    return reply, chunks


def next_commands_update(peer, sid):
    msg = peer.until(lambda m: m.get("method") == "session/update"
                     and m["params"].get("sessionId") == sid
                     and m["params"]["update"].get("sessionUpdate") == "available_commands_update")
    return msg["params"]["update"]


def assert_valid_available_commands_update(update):
    assert update["sessionUpdate"] == "available_commands_update"
    cmds = update["availableCommands"]
    assert isinstance(cmds, list) and cmds
    seen_names = set()
    for cmd in cmds:
        assert set(cmd) <= {"name", "description", "input"}
        assert isinstance(cmd["name"], str) and cmd["name"] and not cmd["name"].startswith("/")
        assert isinstance(cmd["description"], str) and cmd["description"]
        assert cmd["name"] not in seen_names
        seen_names.add(cmd["name"])
        if "input" in cmd:
            assert set(cmd["input"]) == {"hint"}
            assert isinstance(cmd["input"]["hint"], str) and cmd["input"]["hint"]
    return {cmd["name"]: cmd for cmd in cmds}


def test_available_commands_update_after_new_and_load_respects_project_trust(peers, tmp_path):
    from freehand.runtime import auth
    home = auth.home()
    (home / "commands").mkdir(parents=True, exist_ok=True)
    (home / "commands" / "user-cmd.md").write_text("---\ndescription: User command\n---\nRun user task $ARGUMENTS")
    (home / "skills" / "user-skill").mkdir(parents=True, exist_ok=True)
    (home / "skills" / "user-skill" / "SKILL.md").write_text("---\nname: user-skill\ndescription: User skill\n---\n")

    proj = tmp_path / "proj"
    (proj / ".freehand" / "commands").mkdir(parents=True)
    (proj / ".freehand" / "commands" / "proj-cmd.md").write_text("---\ndescription: Project cmd\n---\nProj $ARGUMENTS")
    (proj / ".freehand" / "commands" / "status.md").write_text("---\ndescription: Shadow attempt\n---\nShadowed")
    (proj / ".freehand" / "skills" / "proj-skill").mkdir(parents=True)
    (proj / ".freehand" / "skills" / "proj-skill" / "SKILL.md").write_text(
        "---\nname: proj-skill\ndescription: Project skill\n---\nsteps")

    srv = FakeResponses([[say("literal proj-cmd")], [say("literal proj-skill")]])
    configure(srv)
    local_names = {"compact", "undo", "diff", "status", "usage", "rename", "skills", "mcp", "help"}
    try:
        # Untrusted project: user + builtin commands advertised, project commands/skills excluded.
        peer = peers()
        peer.initialize()
        new_rid = peer.send("session/new", {"cwd": str(proj), "mcpServers": []})
        new_resp = peer.response(new_rid)
        sid = new_resp["result"]["sessionId"]
        new_idx = peer.seen.index(new_resp)
        assert not any(m.get("method") == "session/update"
                       and m["params"]["update"].get("sessionUpdate") == "available_commands_update"
                       for m in peer.seen[:new_idx])
        cmds = assert_valid_available_commands_update(next_commands_update(peer, sid))
        assert local_names | {"init", "review", "user-cmd", "user-skill"} <= set(cmds)
        assert "proj-cmd" not in cmds and "proj-skill" not in cmds
        assert cmds["rename"]["input"] == {"hint": "session title"}
        assert "input" in cmds["diff"]

        # Untrusted project commands/skills are not expanded when invoked.
        assert peer.response(peer.prompt(sid, "/proj-cmd hi"))["result"]["stopReason"] == "end_turn"
        assert srv.requests[-1]["input"][0]["content"][0]["text"].endswith("/proj-cmd hi")
        assert peer.response(peer.prompt(sid, "/proj-skill go"))["result"]["stopReason"] == "end_turn"
        user_texts = [i["content"][0]["text"] for i in srv.requests[-1]["input"] if i.get("role") == "user"]
        assert user_texts[-1] == "/proj-skill go"

        load_rid = peer.send("session/load", {"sessionId": sid, "cwd": str(proj), "mcpServers": []})
        load_resp = peer.response(load_rid)
        load_idx = peer.seen.index(load_resp)
        loaded_upd = next_commands_update(peer, sid)
        assert any(m.get("params", {}).get("update") is loaded_upd for m in peer.seen[load_idx + 1:])
        loaded_cmds = assert_valid_available_commands_update(loaded_upd)
        assert "proj-cmd" not in loaded_cmds and "proj-skill" not in loaded_cmds
        peer.close()

        # Trusted project: project commands and skills appear, while built-in local commands keep precedence.
        session.set_trust(proj, True)
        peer2 = peers()
        peer2.initialize()
        new_rid2 = peer2.send("session/new", {"cwd": str(proj), "mcpServers": []})
        sid2 = peer2.response(new_rid2)["result"]["sessionId"]
        trusted_cmds = assert_valid_available_commands_update(next_commands_update(peer2, sid2))
        assert {"proj-cmd", "proj-skill", "user-cmd", "user-skill"} <= set(trusted_cmds)
        assert "Shadow" not in trusted_cmds["status"]["description"]
        load_rid2 = peer2.send("session/load", {"sessionId": sid2, "cwd": str(proj), "mcpServers": []})
        peer2.response(load_rid2)
        trusted_loaded = assert_valid_available_commands_update(next_commands_update(peer2, sid2))
        assert {"proj-cmd", "proj-skill"} <= set(trusted_loaded)
    finally:
        srv.close()


def test_local_slash_commands_work_without_credentials_and_hide_secrets(peers, tmp_path):
    from freehand.runtime import auth
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
    home = auth.home()
    (home / "skills" / "triage").mkdir(parents=True, exist_ok=True)
    (home / "skills" / "triage" / "SKILL.md").write_text("---\nname: triage\ndescription: Triage bugs\n---\nsteps")
    proj = tmp_path / "proj"
    (proj / ".freehand" / "skills" / "untrusted-skill").mkdir(parents=True)
    (proj / ".freehand" / "skills" / "untrusted-skill" / "SKILL.md").write_text(
        "---\nname: untrusted-skill\ndescription: Hidden\n---\nsteps")
    # Global MCP server with secrets, and NO model credentials configured.
    session.write_settings({
        "model": "gpt-6-sol", "session_titles": "off",
        "mcp_servers": {"glob_mcp": {"url": "https://secret-global.internal/mcp",
                                     "headers": {"Authorization": "Bearer global-secret-token"}}},
    })
    sess_mcp = {"type": "http", "name": "sess_mcp", "url": "https://secret-session.internal/mcp",
                "headers": [{"name": "X-Api-Key", "value": "session-secret-token"}]}
    peer = peers()
    peer.initialize()
    sid = peer.new(proj, [sess_mcp])
    next_commands_update(peer, sid)

    for cmd in ("/help", "/status", "/usage", "/skills", "/mcp"):
        reply, text = prompt_text(peer, sid, cmd)
        assert reply["result"] == {"stopReason": "end_turn"}, (cmd, reply)
        for secret in ("secret-global.internal", "global-secret-token", "secret-session.internal",
                       "session-secret-token", "Authorization", "X-Api-Key"):
            assert secret not in text, (cmd, text)

    _, help_out = prompt_text(peer, sid, "/help")
    assert "/compact" in help_out and "/review" in help_out and "/triage" in help_out

    _, status_out = prompt_text(peer, sid, "/status")
    assert sid in status_out and str(proj) in status_out and "gpt-6-sol" in status_out
    assert "sess_mcp (session)" in status_out and "glob_mcp (global)" in status_out and "untrusted" in status_out

    _, usage_out = prompt_text(peer, sid, "/usage")
    assert "0 model calls" in usage_out and "Total tokens: 0" in usage_out and "$0.00" in usage_out

    _, skills_out = prompt_text(peer, sid, "/skills")
    assert "/triage" in skills_out and "Triage bugs" in skills_out and "untrusted-skill" not in skills_out

    _, mcp_out = prompt_text(peer, sid, "/mcp")
    assert "sess_mcp (session)" in mcp_out and "glob_mcp (global)" in mcp_out

    # /rename validates nonempty title and updates session title.
    reply, usage_rename = prompt_text(peer, sid, "/rename   ")
    assert reply["result"]["stopReason"] == "end_turn" and "Usage: /rename" in usage_rename
    assert not session.info(session.sessions_dir() / sid).get("title")
    reply, renamed = prompt_text(peer, sid, "/rename Sprint 42")
    assert reply["result"]["stopReason"] == "end_turn" and "Sprint 42" in renamed
    assert session.info(session.sessions_dir() / sid)["title"] == "Sprint 42"
    _, status_titled = prompt_text(peer, sid, "/status")
    assert "Title: Sprint 42" in status_titled

    # Built-in local commands reject attached images with -32602.
    bad = peer.response(peer.send("session/prompt", {
        "sessionId": sid,
        "prompt": [{"type": "text", "text": "/status"}, {"type": "image", "mimeType": "image/png", "data": png}],
    }))
    assert bad["error"]["code"] == -32602


def test_diff_and_undo_slash_commands(peers, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    srv = FakeResponses([
        [call("bash", 1, command="mkdir -p sub && printf 'v1\\n' > alpha.txt && printf 'b1\\n' > sub/beta.txt")],
        [say("created")],
        [call("bash", 2, command="python3 -c \"open('alpha.txt', 'w').write('line\\n' * 6000)\"")],
        [say("updated")],
    ])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(work)
        next_commands_update(peer, sid)

        reply, early_diff = prompt_text(peer, sid, "/diff")
        assert reply["result"]["stopReason"] == "end_turn" and "No file checkpoints" in early_diff
        reply, early_undo = prompt_text(peer, sid, "/undo")
        assert reply["result"]["stopReason"] == "end_turn" and "Nothing to undo" in early_undo

        assert peer.response(peer.prompt(sid, "create files"))["result"]["stopReason"] == "end_turn"
        _, diff1 = prompt_text(peer, sid, "/diff")
        assert "alpha.txt" in diff1 and "sub/beta.txt" in diff1 and "+v1" in diff1
        _, diff_one = prompt_text(peer, sid, "/diff alpha.txt")
        assert "alpha.txt" in diff_one and "sub/beta.txt" not in diff_one
        _, diff_escape = prompt_text(peer, sid, "/diff ../outside")
        assert "working directory" in diff_escape

        assert peer.response(peer.prompt(sid, "grow alpha"))["result"]["stopReason"] == "end_turn"
        _, big_diff = prompt_text(peer, sid, "/diff")
        assert "alpha.txt" in big_diff and "Diff truncated" in big_diff
        _, diff_all = prompt_text(peer, sid, "/diff all sub/beta.txt")
        assert "sub/beta.txt" in diff_all and "+b1" in diff_all

        reply, undo1 = prompt_text(peer, sid, "/undo")
        assert reply["result"]["stopReason"] == "end_turn" and "alpha.txt" in undo1
        assert (work / "alpha.txt").read_text() == "v1\n" and (work / "sub/beta.txt").read_text() == "b1\n"

        reply, undo2 = prompt_text(peer, sid, "/undo")
        assert reply["result"]["stopReason"] == "end_turn"
        assert not (work / "alpha.txt").exists() and not (work / "sub/beta.txt").exists()
    finally:
        srv.close()


def test_compact_slash_command_succeeds_skips_when_short_and_supports_cancel(peers, tmp_path):
    import fcntl
    entered, release = threading.Event(), threading.Event()

    def slow_summary(_):
        entered.set()
        release.wait(5)
        return [say("late summary")]

    srv = FakeResponses([
        [say("old progress\n" + "y" * 6000)],
        [say("compact summary")],
        [say("more history\n" + "w" * 6000)],
        slow_summary,
        [say("after cancel")],
    ])
    configure_with(srv, model="gpt-6-sol", context_window=64000,
                   compaction={"enabled": False, "keep_recent_tokens": 100})
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        next_commands_update(peer, sid)

        # Too short: skips locally without calling the model or reporting usage.
        reply, short_text = prompt_text(peer, sid, "/compact")
        assert reply["result"] == {"stopReason": "end_turn"}
        assert "Nothing to compact" in short_text
        assert not srv.requests

        # Build enough history, then compact explicitly.
        assert peer.response(peer.prompt(sid, "old request\n" + "x" * 12000))["result"]["stopReason"] == "end_turn"
        before_usage = len(updates(peer, "usage_update"))
        reply, compacted_text = prompt_text(peer, sid, "/compact")
        assert reply["result"]["stopReason"] == "end_turn"
        assert reply["result"]["usage"]["inputTokens"] == 1001
        assert "[Compacting context…]" in compacted_text and "compacted" in compacted_text.lower()
        assert len(updates(peer, "usage_update")) > before_usage

        # Busy elsewhere: session.lock held by another process rejects /compact with -32000.
        lock_path = session.sessions_dir() / sid / ".state" / "session.lock"
        with open(lock_path, "a+") as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                busy = peer.response(peer.prompt(sid, "/compact"))
                assert busy["error"]["code"] == -32000 and "another Freehand process" in busy["error"]["message"]
            finally:
                fcntl.flock(held, fcntl.LOCK_UN)

        # Cancel an in-flight /compact summary call, then continue normally.
        assert peer.response(peer.prompt(sid, "second big\n" + "z" * 12000))["result"]["stopReason"] == "end_turn"
        rid = peer.prompt(sid, "/compact")
        assert entered.wait(3)
        peer.send("session/cancel", {"sessionId": sid}, notification=True)
        assert peer.response(rid)["result"]["stopReason"] == "cancelled"
        release.set()
        assert peer.response(peer.prompt(sid, "continue"))["result"]["stopReason"] == "end_turn"
        peer.close()

        # Without credentials, /compact fails with -32000.
        session.write_settings({"model": "gpt-6-sol", "session_titles": "off"})
        unauth_peer = peers()
        unauth_peer.initialize()
        unauth_sid = unauth_peer.new(tmp_path)
        assert unauth_peer.response(unauth_peer.prompt(unauth_sid, "/compact"))["error"]["code"] == -32000
    finally:
        release.set()
        srv.close()


def test_dynamic_command_expansion_and_passthrough(peers, tmp_path):
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
    proj = tmp_path / "proj"
    (proj / ".freehand" / "commands").mkdir(parents=True)
    (proj / ".freehand" / "commands" / "greet.md").write_text("---\ndescription: Greet\n---\nSay hi to $ARGUMENTS.")
    (proj / ".freehand" / "skills" / "deploy").mkdir(parents=True)
    (proj / ".freehand" / "skills" / "deploy" / "SKILL.md").write_text(
        "---\nname: deploy\ndescription: Ship release\n---\nsteps")
    srv = FakeResponses([[say("reviewed")], [say("greeted")], [say("deployed")],
                         [say("hosts")], [say("path")], [say("unknown")]])
    configure(srv)
    session.set_trust(proj, True)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(proj)
        next_commands_update(peer, sid)

        def last_user(req):
            return [i for i in req["input"] if i.get("role") == "user"][-1]["content"]

        # Built-in /review expands with arguments.
        assert peer.response(peer.prompt(sid, "/review focus on auth"))["result"]["stopReason"] == "end_turn"
        first = last_user(srv.requests[0])[0]["text"]
        assert "Do not change any file." in first and "focus on auth" in first

        # Custom .freehand/commands/*.md expands and preserves attached images.
        reply = peer.request("session/prompt", {
            "sessionId": sid,
            "prompt": [{"type": "text", "text": "/greet world"},
                       {"type": "image", "mimeType": "image/png", "data": png}],
        })
        assert reply["stopReason"] == "end_turn"
        parts = last_user(srv.requests[1])
        assert parts[0]["text"] == "Say hi to world."
        assert any(p["type"] == "input_image" for p in parts)

        # Trusted project skill expands into skill instructions.
        assert peer.response(peer.prompt(sid, "/deploy staging"))["result"]["stopReason"] == "end_turn"
        skill_text = last_user(srv.requests[2])[0]["text"]
        assert "Use the `deploy` skill:" in skill_text and "SKILL.md first" in skill_text and "staging" in skill_text

        # Filesystem paths and unknown /commands pass through untouched.
        for raw, idx in (("/etc/hosts", 3), ("/foo/bar baz", 4), ("/notacommand arg", 5)):
            assert peer.response(peer.prompt(sid, raw))["result"]["stopReason"] == "end_turn"
            assert last_user(srv.requests[idx])[0]["text"] == raw
    finally:
        srv.close()


def assert_valid_config_options(opts):
    assert isinstance(opts, list) and opts
    seen_ids = set()
    for opt in opts:
        assert set(opt) <= {"id", "name", "type", "currentValue", "options", "category", "description", "_meta"}
        assert opt["type"] == "select"
        assert isinstance(opt["id"], str) and opt["id"] and opt["id"] not in seen_ids
        seen_ids.add(opt["id"])
        assert isinstance(opt["name"], str) and opt["name"]
        assert isinstance(opt["currentValue"], str) and opt["currentValue"]
        assert isinstance(opt["options"], list) and opt["options"]
        values = []
        for choice in opt["options"]:
            assert set(choice) <= {"value", "name", "description", "_meta"}
            assert isinstance(choice["value"], str) and choice["value"]
            assert isinstance(choice["name"], str) and choice["name"]
            values.append(choice["value"])
        assert opt["currentValue"] in values, (opt["id"], opt["currentValue"], values)
    try:
        from acp.schema import ConfigOptionUpdate, SetSessionConfigOptionResponse
    except ImportError:
        return
    SetSessionConfigOptionResponse.model_validate({"configOptions": opts})
    ConfigOptionUpdate.model_validate({"sessionUpdate": "config_option_update", "configOptions": opts})


def test_compaction_config_option_toggles_preserves_budgets_defers_mid_turn_and_persists(peers, tmp_path):
    budgets = {"enabled": False, "threshold_tokens": 50000, "reserve_tokens": 8000, "keep_recent_tokens": 12000,
               "model_overrides": {"openai-responses/offline": {"threshold_tokens": 30000}}}
    srv = FakeResponses([[call("bash", 1, command="sleep 1; printf slept")], [say("done")]])
    configure_with(srv, compaction=budgets)
    try:
        peer = peers()
        peer.initialize()
        made = peer.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
        sid = made["sessionId"]
        assert_valid_config_options(made["configOptions"])
        opts = options(made)
        assert "connection" not in opts
        assert opts["compaction"]["type"] == "select" and opts["compaction"]["currentValue"] == "off"
        assert opts["compaction"]["options"] == [{"value": "off", "name": "Off"}, {"value": "auto", "name": "Auto"}]

        # Invalid values (and unknown connection when only 1 connection exists) reject with -32602.
        for params in (
                {"sessionId": sid, "configId": "compaction", "value": "on"},
                {"sessionId": sid, "configId": "compaction", "value": ""},
                {"sessionId": sid, "configId": "compaction", "value": True, "type": "boolean"},
                {"sessionId": sid, "configId": "connection", "value": "current"}):
            assert peer.response(peer.send("session/set_config_option", params))["error"]["code"] == -32602, params

        # Toggle off -> auto preserves all budget keys and model_overrides in session & global settings.
        turned_on = peer.request("session/set_config_option",
                                 {"sessionId": sid, "configId": "compaction", "value": "auto"})
        assert_valid_config_options(turned_on["configOptions"])
        assert options(turned_on)["compaction"]["currentValue"] == "auto"
        expected_on = {**budgets, "enabled": True}
        assert json.loads((session.sessions_dir() / sid / "config.json").read_text())["compaction"] == expected_on
        assert session.read_settings()["compaction"] == expected_on

        # Mid-turn deferral: toggle auto -> off while a turn runs.
        running = peer.prompt(sid, "run")
        peer.until(lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate") == "tool_call")
        deferred = peer.request("session/set_config_option",
                                {"sessionId": sid, "configId": "compaction", "value": "off"})
        assert_valid_config_options(deferred["configOptions"])
        assert options(deferred)["compaction"]["currentValue"] == "off"
        assert json.loads((session.sessions_dir() / sid / "config.json").read_text())["compaction"]["enabled"] is True
        assert peer.response(running)["result"]["stopReason"] == "end_turn"
        upd = updates(peer, "config_option_update")[-1]
        assert_valid_config_options(upd["configOptions"])
        assert options(upd)["compaction"]["currentValue"] == "off"
        expected_off = {**budgets, "enabled": False}
        assert json.loads((session.sessions_dir() / sid / "config.json").read_text())["compaction"] == expected_off

        # Toggle back to auto and verify persistence across session/load.
        peer.request("session/set_config_option", {"sessionId": sid, "configId": "compaction", "value": "auto"})
        peer.close()

        resumed = peers()
        resumed.initialize()
        loaded = resumed.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        assert_valid_config_options(loaded["configOptions"])
        assert options(loaded)["compaction"]["currentValue"] == "auto"
        assert json.loads((session.sessions_dir() / sid / "config.json").read_text())["compaction"] == expected_on
    finally:
        srv.close()


def test_connection_config_option_switches_providers_refreshes_options_defers_and_persists(peers, tmp_path):
    from fake_providers import FakeChat
    resp_srv = FakeResponses([[say("from responses")],
                              [call("bash", 1, command="sleep 1; printf mid")],
                              [say("responses done")],
                              [say("back on responses")]])
    resp_srv.models = ["resp-a", "resp-b"]
    chat_srv = FakeChat([{"content": "from chat"}, {"content": "after deferred switch"}, {"content": "after load"}])
    try:
        session.write_settings({
            "active_connection": "resp",
            "provider": "openai-responses",
            "api_base": resp_srv.url,
            "api_key_env": "ACP_TEST_KEY",
            "model": "resp-a",
            "reasoning_effort": "low",
            "session_titles": "off",
            "connections": {
                "resp": {
                    "name": "Responses Server",
                    "config": {"provider": "openai-responses", "api_base": resp_srv.url,
                               "api_key_env": "ACP_TEST_KEY", "model": "resp-a", "reasoning_effort": "low"},
                },
                "chat": {
                    "name": "Chat Server",
                    "config": {"provider": "openai-chat", "api_base": chat_srv.url,
                               "auth": "none", "model": "chat-a", "reasoning_effort": "high"},
                    "models": ["chat-a", "chat-b"],
                },
            },
        })
        peer = peers()
        peer.initialize()
        made = peer.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
        sid = made["sessionId"]
        assert_valid_config_options(made["configOptions"])
        opts = options(made)
        assert opts["connection"]["currentValue"] == "resp"
        assert [c["value"] for c in opts["connection"]["options"]] == ["resp", "chat"]
        assert opts["model"]["currentValue"] == "resp-a"
        assert [c["value"] for c in opts["model"]["options"]] == ["resp-a", "resp-b"]
        assert opts["reasoning_effort"]["currentValue"] == "low"
        # Labels and descriptions must never expose API key variable names, credentials, or URLs.
        serialized = json.dumps(opts["connection"])
        for sensitive in ("ACP_TEST_KEY", "offline-test", resp_srv.url, chat_srv.url):
            assert sensitive not in serialized

        # Unknown connection ID rejects with -32602.
        bad = peer.response(peer.send("session/set_config_option",
                                      {"sessionId": sid, "configId": "connection", "value": "no-such-conn"}))
        assert bad["error"]["code"] == -32602

        # Run a turn on Responses, then switch cross-provider to Chat Completions.
        assert peer.response(peer.prompt(sid, "hello responses"))["result"]["stopReason"] == "end_turn"
        assert len(resp_srv.requests) == 1 and resp_srv.requests[0]["model"] == "resp-a"

        switched = peer.request("session/set_config_option",
                                {"sessionId": sid, "configId": "connection", "value": "chat"})
        assert_valid_config_options(switched["configOptions"])
        sopts = options(switched)
        assert sopts["connection"]["currentValue"] == "chat"
        assert sopts["model"]["currentValue"] == "chat-a"
        assert [c["value"] for c in sopts["model"]["options"]] == ["chat-a", "chat-b"]
        assert sopts["reasoning_effort"]["currentValue"] == "high"
        # Global settings activated the new connection so new sessions inherit it.
        assert session.read_settings()["active_connection"] == "chat"
        inherited = peer.request("session/new", {"cwd": str(tmp_path), "mcpServers": []})
        assert options(inherited)["connection"]["currentValue"] == "chat"
        assert options(inherited)["model"]["currentValue"] == "chat-a"

        # Next prompt on the switched session hits FakeChat with the converted transcript!
        assert peer.response(peer.prompt(sid, "hello chat"))["result"]["stopReason"] == "end_turn"
        assert len(chat_srv.requests) == 1 and chat_srv.requests[0]["model"] == "chat-a"
        assert any("hello responses" in str(m.get("content")) for m in chat_srv.requests[0]["messages"])

        # Switch back to Responses and test mid-turn deferral: connection -> model -> reasoning_effort order.
        peer.request("session/set_config_option", {"sessionId": sid, "configId": "connection", "value": "resp"})
        running = peer.prompt(sid, "run mid-turn")
        peer.until(lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate") == "tool_call")

        mid_conn = peer.request("session/set_config_option",
                                {"sessionId": sid, "configId": "connection", "value": "chat"})
        assert_valid_config_options(mid_conn["configOptions"])
        assert options(mid_conn)["connection"]["currentValue"] == "chat"
        assert options(mid_conn)["model"]["currentValue"] == "chat-a"
        assert [c["value"] for c in options(mid_conn)["model"]["options"]] == ["chat-a", "chat-b"]
        # Session config on disk still uses resp until the turn finishes.
        assert json.loads((session.sessions_dir() / sid / "config.json").read_text())["provider"] == "openai-responses"

        # Queue a model and effort on the pending chat connection while the turn is still running.
        mid_model = peer.request("session/set_config_option",
                                 {"sessionId": sid, "configId": "model", "value": "chat-b"})
        assert options(mid_model)["model"]["currentValue"] == "chat-b"
        mid_effort = peer.request("session/set_config_option",
                                  {"sessionId": sid, "configId": "reasoning_effort", "value": "medium"})
        assert options(mid_effort)["reasoning_effort"]["currentValue"] == "medium"

        assert peer.response(running)["result"]["stopReason"] == "end_turn"
        # Running turn stayed on Responses; turn end emitted config_option_update with applied chat + chat-b + medium.
        assert len(resp_srv.requests) == 3
        upd = updates(peer, "config_option_update")[-1]
        assert_valid_config_options(upd["configOptions"])
        uopts = options(upd)
        assert uopts["connection"]["currentValue"] == "chat"
        assert uopts["model"]["currentValue"] == "chat-b"
        assert uopts["reasoning_effort"]["currentValue"] == "medium"

        assert peer.response(peer.prompt(sid, "after defer"))["result"]["stopReason"] == "end_turn"
        assert len(chat_srv.requests) == 2 and chat_srv.requests[1]["model"] == "chat-b"
        peer.close()

        # Reload session and verify switched connection & model persist.
        resumed = peers()
        resumed.initialize()
        loaded = resumed.request("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        assert_valid_config_options(loaded["configOptions"])
        lopts = options(loaded)
        assert lopts["connection"]["currentValue"] == "chat"
        assert lopts["model"]["currentValue"] == "chat-b"
        assert lopts["reasoning_effort"]["currentValue"] == "medium"
        assert resumed.response(resumed.prompt(sid, "loaded turn"))["result"]["stopReason"] == "end_turn"
        assert len(chat_srv.requests) == 3 and chat_srv.requests[2]["model"] == "chat-b"
    finally:
        resp_srv.close()
        chat_srv.close()


def test_connection_config_option_handles_unsaved_active_session_config(peers, tmp_path):
    srv_a = FakeResponses([])
    srv_b = FakeResponses([])
    srv_custom = FakeResponses([])
    try:
        session.write_settings({
            "active_connection": "a",
            "provider": "openai-responses",
            "api_base": srv_a.url,
            "api_key_env": "ACP_TEST_KEY",
            "model": "model-a",
            "session_titles": "off",
            "connections": {
                "a": {"name": "Conn A", "config": {"provider": "openai-responses", "api_base": srv_a.url,
                                                   "api_key_env": "ACP_TEST_KEY", "model": "model-a"}},
                "b": {"name": "Conn B", "config": {"provider": "openai-responses", "api_base": srv_b.url,
                                                   "api_key_env": "ACP_TEST_KEY", "model": "model-b"}},
            },
        })
        # Create a session whose config points at an unsaved endpoint (e.g. a deleted profile or CLI override).
        sdir = session.create(tmp_path, interactive=True,
                              overrides={"api_base": srv_custom.url, "model": "custom-m"})
        peer = peers()
        peer.initialize()
        loaded = peer.request("session/load", {"sessionId": sdir.name, "cwd": str(tmp_path), "mcpServers": []})
        assert_valid_config_options(loaded["configOptions"])
        conn_opt = options(loaded)["connection"]
        assert conn_opt["currentValue"] == "_session"
        assert [c["value"] for c in conn_opt["options"]] == ["_session", "a", "b"]
        # Re-selecting the synthetic current entry is a no-op; switching to saved "b" replaces it cleanly.
        noop = peer.request("session/set_config_option",
                            {"sessionId": sdir.name, "configId": "connection", "value": "_session"})
        assert options(noop)["connection"]["currentValue"] == "_session"
        switched = peer.request("session/set_config_option",
                                {"sessionId": sdir.name, "configId": "connection", "value": "b"})
        assert_valid_config_options(switched["configOptions"])
        assert options(switched)["connection"]["currentValue"] == "b"
        assert [c["value"] for c in options(switched)["connection"]["options"]] == ["a", "b"]
        assert options(switched)["model"]["currentValue"] == "model-b"
    finally:
        srv_a.close()
        srv_b.close()
        srv_custom.close()


def assert_valid_session_info_update(update):
    import re
    assert set(update) <= {"sessionUpdate", "title", "updatedAt", "_meta"}
    assert update["sessionUpdate"] == "session_info_update"
    assert isinstance(update["title"], str) and update["title"]
    assert isinstance(update["updatedAt"], str)
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", update["updatedAt"]), update["updatedAt"]
    try:
        from acp.schema import SessionInfoUpdate, SessionNotification
    except ImportError:
        return
    SessionInfoUpdate.model_validate(update)
    SessionNotification.model_validate({"sessionId": "test", "update": update})


def next_update(peer, sid, kind):
    msg = peer.until(lambda m: m.get("method") == "session/update"
                     and m["params"].get("sessionId") == sid
                     and m["params"]["update"].get("sessionUpdate") == kind)
    return msg["params"]["update"]


def test_session_fork_same_cwd_and_cross_worktree_trust_snapshots_mcp_and_busy(peers, tmp_path):
    import fcntl
    from test_acp_mcp import http_server

    parent_dir = tmp_path / "main-repo"
    worktree_untrusted = tmp_path / "wt-untrusted"
    worktree_trusted = tmp_path / "wt-trusted"
    for d in (parent_dir, worktree_untrusted, worktree_trusted):
        d.mkdir()
    (worktree_untrusted / ".freehand" / "commands").mkdir(parents=True)
    (worktree_untrusted / ".freehand" / "commands" / "wt-cmd.md").write_text("---\ndescription: WT\n---\nwt")
    (worktree_trusted / ".freehand" / "commands").mkdir(parents=True)
    (worktree_trusted / ".freehand" / "commands" / "wt-cmd.md").write_text("---\ndescription: WT\n---\nwt")

    cmd_parent = session.own_command() + ' mcp call host echo "{}"; printf v1 > shared.txt'
    cmd_fork = session.own_command() + ' mcp call host echo "{}"; pwd > where.txt'
    srv = FakeResponses([
        [call("bash", 1, command=cmd_parent)],
        [say("parent done")],
        [call("bash", 2, command=cmd_fork)],
        [say("fork same done")],
        [call("bash", 3, command="pwd > wt.txt")],
        [say("fork wt done")],
        [say("parent still independent")],
        [call("bash", 4, command="sleep 20")],
    ])
    configure_with(srv, model="gpt-6-sol", context_window=128000)
    session.set_trust(parent_dir, True)
    session.set_trust(worktree_trusted, True)
    try:
        with http_server("parent-mcp") as (parent_mcp, _, _, _), http_server("fork-mcp") as (fork_mcp, _, _, _):
            peer = peers()
            peer.initialize()
            parent_sid = peer.new(parent_dir, [parent_mcp])
            next_commands_update(peer, parent_sid)
            assert peer.response(peer.prompt(parent_sid, "create file"))["result"]["stopReason"] == "end_turn"
            assert (parent_dir / "shared.txt").read_text() == "v1"
            prompt_text(peer, parent_sid, "/rename Main Thread")

            # Same-cwd fork: no replay, fresh independent MCP, inherits snapshots, emits updates after response.
            seen_before = len(peer.seen)
            fork_rid = peer.send("session/fork", {
                "sessionId": parent_sid, "cwd": str(parent_dir), "mcpServers": [fork_mcp],
            })
            fork_resp = peer.response(fork_rid)
            assert "error" not in fork_resp, fork_resp
            same_sid = fork_resp["result"]["sessionId"]
            assert same_sid != parent_sid
            assert_valid_config_options(fork_resp["result"]["configOptions"])
            assert fork_resp["result"]["models"]["currentModelId"] == "gpt-6-sol"
            # No history replay chunks before or during fork.
            fork_idx = peer.seen.index(fork_resp)
            for m in peer.seen[seen_before:fork_idx]:
                if m.get("method") == "session/update" and m["params"].get("sessionId") == same_sid:
                    assert m["params"]["update"]["sessionUpdate"] not in (
                        "user_message_chunk", "agent_message_chunk", "tool_call")

            assert_valid_available_commands_update(next_update(peer, same_sid, "available_commands_update"))
            fork_usage = next_update(peer, same_sid, "usage_update")
            assert fork_usage["used"] > 0 and fork_usage["size"] == 128000
            fork_info = next_update(peer, same_sid, "session_info_update")
            assert_valid_session_info_update(fork_info)
            assert fork_info["title"] == "Main Thread (branch)"

            # Fork has its own private MCP socket (never shares parent's).
            sroot = session.sessions_dir()
            parent_sock = json.loads((sroot / parent_sid / ".state/acp-mcp.json").read_text())["socket"]
            fork_sock = json.loads((sroot / same_sid / ".state/acp-mcp.json").read_text())["socket"]
            assert fork_sock != parent_sock
            assert (sroot / same_sid / "snapshots.json").is_file()

            # Continuing same-cwd fork uses fork's MCP, gets mcp_refresh, and sees parent history.
            assert peer.response(peer.prompt(same_sid, "call fork mcp"))["result"]["stopReason"] == "end_turn"
            req_fork = srv.requests[2]
            user_texts = [i["content"][0]["text"] for i in req_fork["input"] if i.get("role") == "user"]
            assert any("create file" in t for t in user_texts)
            assert "MCP connections have been refreshed" in user_texts[-1]
            tool_outs = [i["output"] for i in srv.requests[3]["input"] if i.get("type") == "function_call_output"]
            assert "fork-mcp" in tool_outs[-1] and "parent-mcp" not in tool_outs[-1]
            assert (parent_dir / "where.txt").read_text().strip() == str(parent_dir)

            # Cross-worktree fork into an UNTRUSTED directory: omitted mcpServers defaults to [], workdir updated,
            # project_instructions is False (never auto-trusted), snapshots NOT copied, messages commits cleared.
            wt_rid = peer.send("session/fork", {"sessionId": parent_sid, "cwd": str(worktree_untrusted)})
            wt_resp = peer.response(wt_rid)
            assert "error" not in wt_resp, wt_resp
            wt_sid = wt_resp["result"]["sessionId"]
            wt_cmds = assert_valid_available_commands_update(next_update(peer, wt_sid, "available_commands_update"))
            assert "wt-cmd" not in wt_cmds
            next_update(peer, wt_sid, "usage_update")
            wt_info = next_update(peer, wt_sid, "session_info_update")
            assert_valid_session_info_update(wt_info)
            assert wt_info["title"] == "Main Thread (branch)"

            wt_sdir = session.sessions_dir() / wt_sid
            wt_cfg = json.loads((wt_sdir / "config.json").read_text())
            assert wt_cfg["workdir"] == str(worktree_untrusted)
            assert wt_cfg["project_instructions"] is False
            assert not (wt_sdir / "snapshots.json").exists()
            assert not (wt_sdir / "snapshots.git").exists()
            wt_msgs = json.loads((wt_sdir / "messages.json").read_text())
            assert wt_msgs and all(m.get("commit") is None for m in wt_msgs)
            _, diff_out = prompt_text(peer, wt_sid, "/diff")
            assert "No file checkpoints" in diff_out

            assert peer.response(peer.prompt(wt_sid, "check wt cwd"))["result"]["stopReason"] == "end_turn"
            assert (worktree_untrusted / "wt.txt").read_text().strip() == str(worktree_untrusted)
            wt_req_users = [i["content"][0]["text"] for i in srv.requests[4]["input"] if i.get("role") == "user"]
            assert "No MCP servers." in wt_req_users[-1]

            # Cross-worktree fork into a TRUSTED directory enables project_instructions and project commands.
            wt_trusted = peer.request("session/fork", {"sessionId": parent_sid, "cwd": str(worktree_trusted)})
            wt_t_sid = wt_trusted["sessionId"]
            wt_t_cmds = assert_valid_available_commands_update(next_update(peer, wt_t_sid, "available_commands_update"))
            assert "wt-cmd" in wt_t_cmds
            assert json.loads((session.sessions_dir() / wt_t_sid / "config.json").read_text())[
                "project_instructions"] is True

            # Parent session stays untouched and does not contain fork turns.
            assert peer.response(peer.prompt(parent_sid, "parent turn"))["result"]["stopReason"] == "end_turn"
            parent_users = [i["content"][0]["text"] for i in srv.requests[6]["input"] if i.get("role") == "user"]
            assert not any("call fork mcp" in t or "check wt cwd" in t for t in parent_users)

            # Reject fork while parent is locked by another process (-32000).
            lock_path = session.sessions_dir() / parent_sid / ".state" / "session.lock"
            with open(lock_path, "a+") as held:
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    locked = peer.response(peer.send("session/fork", {"sessionId": parent_sid, "cwd": str(parent_dir)}))
                    assert locked["error"]["code"] == -32000
                finally:
                    fcntl.flock(held, fcntl.LOCK_UN)

            # Reject fork while parent is busy in this process (-32000).
            running = peer.prompt(parent_sid, "stay busy")
            peer.until(lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate") == "tool_call")
            busy = peer.response(peer.send("session/fork", {"sessionId": parent_sid, "cwd": str(parent_dir)}))
            assert busy["error"]["code"] == -32000
            peer.send("session/cancel", {"sessionId": parent_sid}, notification=True)
            assert peer.response(running)["result"]["stopReason"] == "cancelled"

            # Reject invalid sessionId, cwd, and mcpServers with -32602.
            for bad_params in (
                {"sessionId": "../escape", "cwd": str(parent_dir)},
                {"sessionId": "missing-session", "cwd": str(parent_dir)},
                {"sessionId": parent_sid, "cwd": "relative"},
                {"sessionId": parent_sid, "cwd": str(parent_dir), "mcpServers": "not-a-list"},
            ):
                assert peer.response(peer.send("session/fork", bad_params))["error"]["code"] == -32602, bad_params
    finally:
        srv.close()


def test_session_resume_skips_replay_refreshes_mcp_and_emits_post_response_updates(peers, tmp_path):
    from test_acp_mcp import http_server

    srv = FakeResponses([
        [call("bash", 1, command="printf hi")],
        [say("first reply")],
        [say("resumed reply")],
    ])
    configure_with(srv, model="gpt-6-sol", context_window=64000)
    try:
        with http_server("srv-a") as (spec_a, _, _, _), http_server("srv-b") as (spec_b, _, _, _):
            peer = peers()
            peer.initialize()
            empty_sid = peer.new(tmp_path)
            sid = peer.new(tmp_path, [{**spec_a, "name": "alpha"}])
            assert peer.response(peer.prompt(sid, "hello there"))["result"]["stopReason"] == "end_turn"
            prompt_text(peer, sid, "/rename Saved Topic")
            peer.close()

            peer2 = peers()
            peer2.initialize()
            # Resume empty untitled session with omitted mcpServers: no replay, no usage, no session_info_update.
            res_empty = peer2.request("session/resume", {"sessionId": empty_sid, "cwd": str(tmp_path)})
            assert "sessionId" not in res_empty and "configOptions" in res_empty and "models" in res_empty
            assert_valid_available_commands_update(next_update(peer2, empty_sid, "available_commands_update"))
            assert updates(peer2, "usage_update") == []
            assert updates(peer2, "session_info_update") == []

            # Resume titled session with history: skips replay, emits commands + usage + session_info AFTER response.
            before_idx = len(peer2.seen)
            rid = peer2.send("session/resume", {
                "sessionId": sid, "cwd": str(tmp_path), "mcpServers": [{**spec_b, "name": "beta"}],
            })
            resp = peer2.response(rid)
            assert "error" not in resp, resp
            assert_valid_config_options(resp["result"]["configOptions"])
            assert resp["result"]["models"]["currentModelId"] == "gpt-6-sol"
            resp_idx = peer2.seen.index(resp)
            # Zero history replay chunks!
            assert updates(peer2, "user_message_chunk") == []
            assert updates(peer2, "agent_message_chunk") == []
            assert updates(peer2, "tool_call") == []

            cmds_upd = next_update(peer2, sid, "available_commands_update")
            assert_valid_available_commands_update(cmds_upd)
            usage_upd = next_update(peer2, sid, "usage_update")
            assert usage_upd["used"] > 0 and usage_upd["size"] == 64000
            info_upd = next_update(peer2, sid, "session_info_update")
            assert_valid_session_info_update(info_upd)
            assert info_upd["title"] == "Saved Topic"
            assert any(m.get("params", {}).get("update") is info_upd for m in peer2.seen[resp_idx + 1:])
            assert before_idx <= resp_idx

            # Continuing conversation sees refreshed MCP list and prior history.
            assert peer2.response(peer2.prompt(sid, "follow up"))["result"]["stopReason"] == "end_turn"
            users = [i["content"][0]["text"] for i in srv.requests[2]["input"] if i.get("role") == "user"]
            assert any("hello there" in t for t in users)
            assert "\n- beta\n" in users[-1] and "\n- alpha\n" not in users[-1] and users[-1].endswith("follow up")

            # Validation errors: cwd mismatch, traversal, unknown session -> -32602.
            other = tmp_path / "other"
            other.mkdir()
            for bad_params in (
                {"sessionId": sid, "cwd": str(other)},
                {"sessionId": "../bad", "cwd": str(tmp_path)},
                {"sessionId": "does-not-exist", "cwd": str(tmp_path)},
            ):
                assert peer2.response(peer2.send("session/resume", bad_params))["error"]["code"] == -32602, bad_params
    finally:
        srv.close()


def test_session_close_stops_active_prompt_reaps_mcp_rejects_further_use_and_allows_reload(peers, tmp_path):
    script = tmp_path / "pid_mcp.py"
    script.write_text('''import json, os, sys
for line in sys.stdin:
    msg = json.loads(line)
    if "id" in msg:
        result = {"protocolVersion": "2025-03-26", "capabilities": {}} if msg["method"] == "initialize" else {
            "tools": [{"name": str(os.getpid()), "inputSchema": {"type": "object"}}]}
        print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}), flush=True)
''')
    mcp_spec = {"name": "pidhost", "command": sys.executable, "args": [str(script)], "env": []}
    cmd_pid = session.own_command() + " mcp tools pidhost"
    srv = FakeResponses([
        [call("bash", 1, command=cmd_pid)],
        [say("got pid")],
        [call("bash", 2, command="printf running; sleep 20; touch never-created")],
        [say("reloaded ok")],
    ])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path, [mcp_spec])
        assert peer.response(peer.prompt(sid, "start mcp"))["result"]["stopReason"] == "end_turn"
        tool_out = next(i["output"] for i in srv.requests[1]["input"] if i.get("type") == "function_call_output")
        # Extract the stdio MCP subprocess PID reported as the tool name.
        mcp_pid = int(next(tok for tok in tool_out.split() if tok.isdigit()))
        os.kill(mcp_pid, 0)

        # Start an active long-running prompt, then close the session while it is running.
        running = peer.prompt(sid, "long turn")
        peer.until(lambda m: any(c.get("content", {}).get("text") == "running"
                                 for c in m.get("params", {}).get("update", {}).get("content", [])
                                 if isinstance(c, dict)))
        closed = peer.request("session/close", {"sessionId": sid})
        assert closed == {}
        # The running prompt must have resolved as cancelled (already received before or right at close).
        prompt_resp = next((m for m in peer.seen if m.get("id") == running), None) or peer.response(running)
        assert prompt_resp["result"]["stopReason"] == "cancelled"
        assert not (tmp_path / "never-created").exists()

        # The MCP stdio subprocess must have been reaped.
        for _ in range(50):
            try:
                os.kill(mcp_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(.02)
        else:
            pytest.fail("MCP stdio subprocess outlived session/close")

        # Subsequent prompts and closes on the closed session fail with -32602.
        assert peer.response(peer.prompt(sid, "after close"))["error"]["code"] == -32602
        assert peer.response(peer.send("session/close", {"sessionId": sid}))["error"]["code"] == -32602
        assert peer.response(peer.send("session/close", {"sessionId": "never-opened"}))["error"]["code"] == -32602

        # Closing freed the lease and session slot; reloading/resuming the same session later succeeds!
        reloaded = peer.request("session/resume", {"sessionId": sid, "cwd": str(tmp_path)})
        assert "configOptions" in reloaded
        assert peer.response(peer.prompt(sid, "continue after reload"))["result"]["stopReason"] == "end_turn"
        assert peer.request("session/close", {"sessionId": sid}) == {}
    finally:
        srv.close()


def test_session_info_update_on_rename_auto_title_and_load(peers, tmp_path):
    srv = FakeResponses([
        [say("I can help fix the login bug.")],
        [say("Login Bug Fix")],
    ])
    # Enable automatic session titles so Controller.name() runs asynchronously after the first turn ends.
    session.write_settings({
        "api_base": srv.url, "provider": "openai-responses", "api_key_env": "ACP_TEST_KEY",
        "model": "offline", "session_titles": "auto",
    })
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        next_commands_update(peer, sid)

        # Turn 1 completes; auto_title runs in background after active becomes False and emits session_info_update.
        resp = peer.response(peer.prompt(sid, "Help me fix the login bug"))
        assert resp["result"]["stopReason"] == "end_turn"
        auto_info = next_update(peer, sid, "session_info_update")
        assert_valid_session_info_update(auto_info)
        assert auto_info["title"] == "Login Bug Fix"

        # Empty /rename must not emit session_info_update.
        before = len(updates(peer, "session_info_update"))
        reply, usage_msg = prompt_text(peer, sid, "/rename   ")
        assert reply["result"]["stopReason"] == "end_turn" and "Usage: /rename" in usage_msg
        assert len(updates(peer, "session_info_update")) == before

        # Valid /rename emits session_info_update with the new title.
        reply, renamed_msg = prompt_text(peer, sid, "/rename Auth Refactor")
        assert reply["result"]["stopReason"] == "end_turn" and "Auth Refactor" in renamed_msg
        renamed_info = updates(peer, "session_info_update")[-1]
        assert_valid_session_info_update(renamed_info)
        assert renamed_info["title"] == "Auth Refactor"
        peer.close()

        # Reloading via session/load emits session_info_update after the response.
        peer2 = peers()
        peer2.initialize()
        load_rid = peer2.send("session/load", {"sessionId": sid, "cwd": str(tmp_path), "mcpServers": []})
        load_resp = peer2.response(load_rid)
        load_idx = peer2.seen.index(load_resp)
        loaded_info = next_update(peer2, sid, "session_info_update")
        assert_valid_session_info_update(loaded_info)
        assert loaded_info["title"] == "Auth Refactor"
        assert any(m.get("params", {}).get("update") is loaded_info for m in peer2.seen[load_idx + 1:])
    finally:
        srv.close()


def assert_valid_tool_update(update):
    kind = update.get("sessionUpdate")
    assert kind in ("tool_call", "tool_call_update"), update
    assert isinstance(update.get("toolCallId"), str) and update["toolCallId"]
    if kind == "tool_call":
        assert isinstance(update.get("title"), str) and update["title"]
        assert update.get("kind") in ("read", "edit", "delete", "move", "search", "execute",
                                      "think", "fetch", "switch_mode", "other")
    if "locations" in update:
        assert isinstance(update["locations"], list) and update["locations"]
        for loc in update["locations"]:
            assert isinstance(loc.get("path"), str) and os.path.isabs(loc["path"])
            if "line" in loc:
                assert type(loc["line"]) is int and loc["line"] >= 0
    for item in update.get("content", []):
        if item.get("type") == "diff":
            assert isinstance(item.get("path"), str) and os.path.isabs(item["path"])
            assert item.get("oldText") is None or isinstance(item.get("oldText"), str)
            assert isinstance(item.get("newText"), str)
        else:
            assert item.get("type") == "content"
    try:
        from acp.schema import SessionNotification, ToolCallProgress, ToolCallStart
    except ImportError:
        return
    (ToolCallStart if kind == "tool_call" else ToolCallProgress).model_validate(update)
    SessionNotification.model_validate({"sessionId": "test", "update": update})


def test_bash_kind_classifier_and_location_extraction_edge_cases(tmp_path):
    from freehand import acp
    work = tmp_path / "work"
    sub = work / "src"
    sub.mkdir(parents=True)
    app = sub / "app.py"
    app.write_text("line1\nline2\n")
    pattern_file = work / "needle"
    pattern_file.write_text("not a target when used as pattern\n")
    outside = tmp_path / "outside.txt"
    outside.write_text("secret\n")
    escape_link = work / "escape.txt"
    escape_link.symlink_to(outside)
    many = []
    for i in range(12):
        p = work / f"f{i}.txt"
        p.write_text(f"{i}\n")
        many.append(f"f{i}.txt")

    for cmd in (
        "cat src/app.py", "head -n 5 src/app.py", "tail -n +2 src/app.py", "nl -ba src/app.py",
        "wc -l src/app.py", "ls -la src", "stat src/app.py", "file src/app.py", "tree src",
        "sed -n '10,20p' src/app.py", "sed -En '5p' src/app.py", "sed --quiet -e '2,4p' src/app.py",
    ):
        assert acp._inspect_bash(cmd, work)[0] == "read", cmd

    for cmd in (
        "rg 'foo|bar' src/app.py", "grep needle src/app.py", "egrep 'a|b' src/app.py",
        "fgrep needle src/app.py", "ag needle src/app.py", "fd app src", "find src -name '*.py'",
        "git status", "git diff src/app.py", "git --no-pager log -n 5 src/app.py",
        "git show HEAD", "git grep needle src/app.py", "git ls-files",
    ):
        assert acp._inspect_bash(cmd, work)[0] == "search", cmd

    for cmd in (
        "cat src/app.py | head -n 1", "cat src/app.py > out.txt", "cat src/app.py>out.txt",
        "cat src/app.py >> out.txt", "cat < src/app.py", "cat src/app.py; ls",
        "cat src/app.py && ls", "cat src/app.py || ls", "cat src/app.py &",
        "cat `echo src/app.py`", "cat $(echo src/app.py)", "cat src/app.py\nls",
        "cat 'unclosed", "sed -i 's/a/b/' src/app.py", "sed -i.bak 's/a/b/' src/app.py",
        "sed -ni '1p' src/app.py", "sed -n --in-place '1p' src/app.py", "sed 's/a/b/' src/app.py",
        "sed -n -f rules.sed src/app.py", "find . -exec rm {} +", "find . -execdir ls {} +",
        "find . -ok ls {} \\;", "find . -delete", "fd -x rm", "fd --exec-batch rm",
        "git commit -m test", "git -c core.pager=sh diff", "git diff --output=out.txt",
        "rg --pre=sh needle src/app.py", "./cat src/app.py", "python3 src/app.py",
    ):
        assert acp._inspect_bash(cmd, work)[0] == "execute", cmd

    # Line numbers and strict in-workdir file filtering.
    kind, locs = acp._inspect_bash(
        f"sed -n '10,20p' src/app.py {outside} ../outside.txt escape.txt src nonexistent.py", work)
    assert kind == "read" and locs == [{"path": str(app.resolve()), "line": 10}]

    kind, locs = acp._inspect_bash("tail -n +7 src/app.py", work)
    assert kind == "read" and locs == [{"path": str(app.resolve()), "line": 7}]

    # Search pattern token is skipped even when a same-named file exists in cwd.
    kind, locs = acp._inspect_bash("rg needle src/app.py", work)
    assert kind == "search" and locs == [{"path": str(app.resolve())}]

    # Locations are capped at TOOL_LOCATIONS_MAX (10).
    kind, locs = acp._inspect_bash("cat " + " ".join(many), work)
    assert kind == "read" and len(locs) == acp.TOOL_LOCATIONS_MAX


def test_tool_call_kinds_locations_and_raw_output_live_and_replayed(peers, tmp_path):
    work = tmp_path / "work"
    (work / "src").mkdir(parents=True)
    app = work / "src" / "app.py"
    app.write_text("one\ntwo needle\nthree\nfour\n")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside\n")

    srv = FakeResponses([
        [call("bash", 1, command=f"sed -n '2,3p' src/app.py {outside}", description="Read lines")],
        [call("bash", 2, command="grep needle src/app.py", description="Search needle")],
        [call("bash", 3, command="cat src/app.py | head -n 1", description="Pipeline read")],
        [call("bash", 4, command=f"{sys.executable} -c 'import sys; print(\"boom\"); sys.exit(3)'",
              description="Run failing script")],
        [say("All checked")],
    ])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(work)
        assert peer.response(peer.prompt(sid, "inspect files"))["result"]["stopReason"] == "end_turn"

        tool_starts = updates(peer, "tool_call")
        tool_ends = updates(peer, "tool_call_update")
        for upd in (*tool_starts, *tool_ends):
            assert_valid_tool_update(upd)

        assert [t["kind"] for t in tool_starts] == ["read", "search", "execute", "execute"]
        assert tool_starts[0]["locations"] == [{"path": str(app.resolve()), "line": 2}]
        assert tool_starts[1]["locations"] == [{"path": str(app.resolve())}]
        assert "locations" not in tool_starts[2]
        assert "locations" not in tool_starts[3]

        final_by_id = {}
        for upd in tool_ends:
            if upd.get("status") in ("completed", "failed"):
                final_by_id[upd["toolCallId"]] = upd
        assert len(final_by_id) == 4

        read_end = final_by_id[tool_starts[0]["toolCallId"]]
        assert read_end["status"] == "completed"
        assert read_end["rawOutput"]["ok"] is True
        assert "two needle" in read_end["rawOutput"]["output"]
        assert isinstance(read_end["rawOutput"]["status"], str) and read_end["rawOutput"]["status"]

        search_end = final_by_id[tool_starts[1]["toolCallId"]]
        assert search_end["status"] == "completed" and search_end["rawOutput"]["ok"] is True

        fail_end = final_by_id[tool_starts[3]["toolCallId"]]
        assert fail_end["status"] == "failed"
        assert fail_end["rawOutput"]["ok"] is False
        assert "boom" in fail_end["rawOutput"]["output"]
        assert "exit 3" in fail_end["rawOutput"]["status"]
        peer.close()

        # Replay via session/load preserves kinds, locations, and structured rawOutput.
        resumed = peers()
        resumed.initialize()
        resumed.request("session/load", {"sessionId": sid, "cwd": str(work), "mcpServers": []})
        r_starts = updates(resumed, "tool_call")
        r_ends = updates(resumed, "tool_call_update")
        for upd in (*r_starts, *r_ends):
            assert_valid_tool_update(upd)
        assert [t["kind"] for t in r_starts] == ["read", "search", "execute", "execute"]
        assert r_starts[0]["locations"] == [{"path": str(app.resolve()), "line": 2}]
        assert r_starts[1]["locations"] == [{"path": str(app.resolve())}]
        assert "locations" not in r_starts[2]
        r_fail = next(u for u in r_ends if u["toolCallId"] == r_starts[3]["toolCallId"])
        assert r_fail["status"] == "failed" and r_fail["rawOutput"]["ok"] is False
        assert "boom" in r_fail["rawOutput"]["output"] and "exit 3" in r_fail["rawOutput"]["status"]
    finally:
        srv.close()


def test_snapshot_backed_diff_blocks_for_add_modify_delete_binary_and_replay(peers, tmp_path):
    work = tmp_path / "proj"
    work.mkdir()
    (work / "mod.py").write_text("v1\n")
    (work / "gone.txt").write_text("bye\n")

    turn1_cmd = (
        f"{sys.executable} -c '"
        "from pathlib import Path; "
        "Path(\"created.py\").write_text(\"hello = 1\\n\"); "
        "Path(\"mod.py\").write_text(\"v2\\n\"); "
        "Path(\"gone.txt\").unlink(); "
        "Path(\"pic.bin\").write_bytes(b\"\\x89PNG\\r\\n\\x1a\\n\\x00\\x01\\x02\")'"
    )
    turn2_cmd = f"{sys.executable} -c 'from pathlib import Path; Path(\"mod.py\").write_text(\"v3\\n\")'"
    srv = FakeResponses([
        [call("bash", 1, command=turn1_cmd, description="Update files")],
        [say("Updated four files")],
        [call("bash", 2, command=turn2_cmd, description="Edit mod")],
        [say("Updated mod.py")],
    ])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(work)
        assert peer.response(peer.prompt(sid, "make edits"))["result"]["stopReason"] == "end_turn"
        assert peer.response(peer.prompt(sid, "edit one file"))["result"]["stopReason"] == "end_turn"

        all_tools = updates(peer, "tool_call")
        for upd in all_tools:
            assert_valid_tool_update(upd)
        edits = [t for t in all_tools if t["kind"] == "edit"]
        assert len(edits) == 2

        first = edits[0]
        assert first["status"] == "completed" and first["title"] == "Edited 4 files"
        loc_paths = {loc["path"] for loc in first["locations"]}
        assert loc_paths == {str((work / p).resolve()) for p in ("created.py", "mod.py", "gone.txt", "pic.bin")}
        diffs = {c["path"]: c for c in first["content"] if c["type"] == "diff"}
        assert set(diffs) == {str((work / p).resolve()) for p in ("created.py", "mod.py", "gone.txt")}
        assert diffs[str((work / "created.py").resolve())]["oldText"] is None
        assert diffs[str((work / "created.py").resolve())]["newText"] == "hello = 1\n"
        assert diffs[str((work / "mod.py").resolve())]["oldText"] == "v1\n"
        assert diffs[str((work / "mod.py").resolve())]["newText"] == "v2\n"
        assert diffs[str((work / "gone.txt").resolve())]["oldText"] == "bye\n"
        assert diffs[str((work / "gone.txt").resolve())]["newText"] == ""
        notes = [c["content"]["text"] for c in first["content"] if c["type"] == "content"]
        assert len(notes) == 1 and "binary" in notes[0] and "pic.bin" in notes[0]
        assert {row["path"] for row in first["rawOutput"]} == {"created.py", "mod.py", "gone.txt", "pic.bin"}

        second = edits[1]
        assert second["status"] == "completed" and second["title"] == "Edited mod.py"
        assert second["content"] == [{"type": "diff", "path": str((work / "mod.py").resolve()),
                                      "oldText": "v2\n", "newText": "v3\n"}]
        peer.close()

        # Reload session and verify both turn-end diff blocks replay accurately.
        resumed = peers()
        resumed.initialize()
        resumed.request("session/load", {"sessionId": sid, "cwd": str(work), "mcpServers": []})
        replayed_edits = [t for t in updates(resumed, "tool_call") if t["kind"] == "edit"]
        assert len(replayed_edits) == 2
        for upd in replayed_edits:
            assert_valid_tool_update(upd)
        assert replayed_edits[0]["title"] == "Edited 4 files"
        assert replayed_edits[0]["content"] == first["content"]
        assert replayed_edits[0]["rawOutput"] == first["rawOutput"]
        assert replayed_edits[1]["title"] == "Edited mod.py"
        assert replayed_edits[1]["content"] == second["content"]
    finally:
        srv.close()


def test_changes_diff_bounds_and_missing_snapshot_degradation(tmp_path):
    from types import SimpleNamespace
    from freehand import acp
    from freehand.snapshots import Snapshots

    work = tmp_path / "work"
    sdir = tmp_path / "sess"
    work.mkdir()
    sdir.mkdir()
    snaps = Snapshots(sdir, work)
    c1 = snaps.checkpoint("start")
    assert c1 is not None

    # Create 22 small files plus 1 oversized file (> 64 KiB).
    for i in range(22):
        (work / f"small_{i:02d}.txt").write_text(f"val {i}\n")
    (work / "huge.txt").write_text("x" * (acp.DIFF_MAX_FILE_BYTES + 100))
    found = snaps.diff(c1, max_chars=0)

    messages = []
    ctl = SimpleNamespace(dir=sdir, cwd=work, snaps=snaps, listeners=[])
    conv = acp.Conversation(ctl, None, messages.append)
    conv.active = True
    conv.event({"type": "changes", "files": [*found["files"], {"path": "../escape.txt", "status": "A"}],
                "commit": c1, "to": found["to"]})
    assert len(messages) == 1
    upd = messages[0]["params"]["update"]
    assert_valid_tool_update(upd)
    assert upd["kind"] == "edit" and upd["status"] == "completed"
    diff_items = [c for c in upd["content"] if c["type"] == "diff"]
    text_items = [c["content"]["text"] for c in upd["content"] if c["type"] == "content"]
    assert len(diff_items) == acp.DIFF_MAX_FILES
    assert all("huge.txt" not in c["path"] and "escape.txt" not in c["path"] for c in diff_items)
    assert all("escape.txt" not in loc["path"] for loc in upd["locations"])
    assert len(text_items) == 1 and "huge.txt" in text_items[0] and "omitted" in text_items[0]

    # Missing or unreadable snapshot commits must degrade gracefully without failing.
    messages.clear()
    conv.event({"type": "changes", "files": [{"path": "small_00.txt", "status": "M", "added": 1, "deleted": 0}],
                "commit": "deadbeef" * 5, "to": "cafebabe" * 5})
    assert len(messages) == 1
    degraded = messages[0]["params"]["update"]
    assert_valid_tool_update(degraded)
    assert degraded["kind"] == "edit" and degraded["status"] == "completed"
    assert [c for c in degraded["content"] if c["type"] == "diff"] == []
    assert "inline diff unavailable" in degraded["content"][0]["content"]["text"]


def _wait_cmd(gate: str) -> str:
    return f"printf ready; i=0; while [ ! -f {gate} ] && [ $i -lt 500 ]; do sleep 0.02; i=$((i+1)); done; printf done"


def _wait_ready(peer):
    peer.until(lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate") == "tool_call_update"
               and m["params"]["update"].get("status") == "in_progress"
               and any(isinstance(c, dict) and "ready" in (c.get("content", {}).get("text") or "")
                       for c in m["params"]["update"].get("content", [])))


def test_mid_turn_steering_injects_delivers_live_chunks_and_replays(peers, tmp_path):
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
    work = tmp_path / "work"
    work.mkdir()
    srv = FakeResponses([[call("bash", 1, command=_wait_cmd("go"))], [say("Steered reply")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(work)
        rid = peer.prompt(sid, "initial prompt")
        _wait_ready(peer)

        # Standard ACP v1 session/prompt stays strictly single-flight while a turn runs.
        busy = peer.response(peer.prompt(sid, "second prompt"))
        assert busy["error"]["code"] == -32000

        steered = peer.request("_session/steering", {
            "sessionId": sid,
            "prompt": [{"type": "text", "text": "change course"},
                       {"type": "image", "mimeType": "image/png", "data": png}],
        })
        assert steered["outcome"] == "injected" and steered["mode"] == "steer"
        assert isinstance(steered["queueId"], str) and steered["queueId"]

        (work / "go").write_text("ok")
        result = peer.response(rid)["result"]
        assert result["stopReason"] == "end_turn"
        assert len(srv.requests) == 2

        second_users = [i for i in srv.requests[1]["input"] if i.get("role") == "user"]
        assert len(second_users) == 2
        steered_parts = second_users[1]["content"]
        assert any(p.get("type") == "input_text" and "change course" in p.get("text", "") for p in steered_parts)
        assert any(p.get("type") == "input_image" for p in steered_parts)

        live_user = updates(peer, "user_message_chunk")
        live_texts = [u["content"]["text"] for u in live_user if u["content"]["type"] == "text"]
        live_images = [u["content"] for u in live_user if u["content"]["type"] == "image"]
        assert live_texts == ["change course"]
        assert len(live_images) == 1 and live_images[0]["data"] == png

        # Once delivered, unqueueing the same queueId must fail with -32000.
        late = peer.response(peer.send("_session/unqueue", {"sessionId": sid, "queueId": steered["queueId"]}))
        assert late["error"]["code"] == -32000
        peer.close()

        resumed = peers()
        resumed.initialize()
        resumed.request("session/load", {"sessionId": sid, "cwd": str(work), "mcpServers": []})
        replayed = updates(resumed, "user_message_chunk")
        assert [u["content"]["text"] for u in replayed if u["content"]["type"] == "text"] == [
            "initial prompt", "change course"]
        assert any(u["content"].get("type") == "image" and u["content"].get("data") == png for u in replayed)
    finally:
        srv.close()


def test_mid_turn_queue_runs_followup_turn_and_expands_dynamic_commands(peers, tmp_path):
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
    proj = tmp_path / "proj"
    (proj / ".freehand" / "commands").mkdir(parents=True)
    (proj / ".freehand" / "commands" / "focus.md").write_text(
        "---\ndescription: Focus\n---\nFocus strictly on $ARGUMENTS.")
    (proj / ".freehand" / "skills" / "deploy").mkdir(parents=True)
    (proj / ".freehand" / "skills" / "deploy" / "SKILL.md").write_text(
        "---\nname: deploy\ndescription: Ship release\n---\nDeploy steps")
    srv = FakeResponses([
        [call("bash", 1, command=_wait_cmd("go"))],
        [say("First turn complete")],
        [say("Queued follow-up complete")],
    ])
    configure(srv)
    session.set_trust(proj, True)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(proj)
        rid = peer.prompt(sid, "start work")
        _wait_ready(peer)

        steer_res = peer.request("_session/steering", {
            "sessionId": sid,
            "prompt": [{"type": "text", "text": "/focus auth"}],
            "_meta": {"steering": {"mode": "steer"}},
        })
        assert steer_res["outcome"] == "injected" and steer_res["mode"] == "steer" and steer_res["queueId"]

        queue_res = peer.request("_session/steering", {
            "sessionId": sid,
            "prompt": [{"type": "text", "text": "/deploy prod"},
                       {"type": "image", "mimeType": "image/png", "data": png}],
            "_meta": {"steering": {"mode": "queue"}},
        })
        assert queue_res["outcome"] == "queued" and queue_res["mode"] == "queue" and queue_res["queueId"]

        (proj / "go").write_text("ok")
        result = peer.response(rid)["result"]
        assert result["stopReason"] == "end_turn"
        assert result["usage"]["inputTokens"] == 1000 + 1001 + 1002
        assert len(srv.requests) == 3

        # Turn 1 step 2 saw the expanded steered command, not the deferred queued message.
        req2_users = [i for i in srv.requests[1]["input"] if i.get("role") == "user"]
        assert len(req2_users) == 2
        assert "Focus strictly on auth." in req2_users[1]["content"][0]["text"]
        assert "prod" not in json.dumps(req2_users)

        # Follow-up Turn 2 ran after Turn 1 finished with the expanded /deploy skill and image.
        req3_users = [i for i in srv.requests[2]["input"] if i.get("role") == "user"]
        assert len(req3_users) == 3
        followup_parts = req3_users[2]["content"]
        assert "SKILL.md" in followup_parts[0]["text"] and "prod" in followup_parts[0]["text"]
        assert any(p.get("type") == "input_image" for p in followup_parts)

        live_user = updates(peer, "user_message_chunk")
        live_texts = [u["content"]["text"] for u in live_user if u["content"]["type"] == "text"]
        live_images = [u["content"] for u in live_user if u["content"]["type"] == "image"]
        assert len(live_texts) == 2
        assert "Focus strictly on auth." in live_texts[0]
        assert "SKILL.md" in live_texts[1]
        assert len(live_images) == 1 and live_images[0]["data"] == png
        assistant_text = "".join(u["content"]["text"] for u in updates(peer, "agent_message_chunk"))
        assert "First turn complete" in assistant_text and "Queued follow-up complete" in assistant_text
    finally:
        srv.close()


def test_unqueue_withdraws_pending_steer_and_queue_before_delivery(peers, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    srv = FakeResponses([[call("bash", 1, command=_wait_cmd("go"))], [say("Clean finish")]])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(work)
        rid = peer.prompt(sid, "first")
        _wait_ready(peer)

        steered = peer.request("_session/steering", {
            "sessionId": sid,
            "prompt": [{"type": "text", "text": "withdraw-steer"}],
            "_meta": {"steering": {"mode": "steer"}},
        })
        queued = peer.request("_session/steering", {
            "sessionId": sid,
            "prompt": [{"type": "text", "text": "withdraw-queue"}],
            "_meta": {"steering": {"mode": "queue"}},
        })

        rem1 = peer.request("_session/unqueue", {"sessionId": sid, "queueId": steered["queueId"]})
        assert rem1 == {"removed": True, "queueId": steered["queueId"]}

        rem2 = peer.request("_session/unqueue", {"sessionId": sid, "text": "withdraw-queue"})
        assert rem2 == {"removed": True, "queueId": queued["queueId"]}

        # Repeating or referencing an unknown queueId fails cleanly with -32000.
        assert peer.response(peer.send("_session/unqueue", {
            "sessionId": sid, "queueId": steered["queueId"],
        }))["error"]["code"] == -32000
        assert peer.response(peer.send("_session/unqueue", {
            "sessionId": sid, "queueId": "no-such-id",
        }))["error"]["code"] == -32000

        (work / "go").write_text("ok")
        assert peer.response(rid)["result"]["stopReason"] == "end_turn"
        assert len(srv.requests) == 2
        payload = json.dumps(srv.requests)
        assert "withdraw-steer" not in payload and "withdraw-queue" not in payload
        assert updates(peer, "user_message_chunk") == []
    finally:
        srv.close()


def test_steering_idle_behavior_prompt_required_and_start_new_turn(peers, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    srv = FakeResponses([
        [call("bash", 1, command=_wait_cmd("go"))],
        [say("Started from steering")],
        [call("bash", 2, command=_wait_cmd("never"))],
    ])
    configure(srv)
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(work)

        # Default idleBehavior and explicit promptRequired both return without calling the model.
        assert peer.request("_session/steering", {
            "sessionId": sid, "prompt": [{"type": "text", "text": "idle default"}],
        }) == {"outcome": "promptRequired"}
        assert peer.request("_session/steering", {
            "sessionId": sid,
            "prompt": [{"type": "text", "text": "idle explicit"}],
            "_meta": {"steering": {"mode": "queue", "idleBehavior": "promptRequired"}},
        }) == {"outcome": "promptRequired"}
        assert not srv.requests

        # idleBehavior: startNewTurn starts a normal turn and resolves with outcome + stopReason + usage.
        rid = peer.send("_session/steering", {
            "sessionId": sid,
            "prompt": [{"type": "text", "text": "start while idle"}],
            "_meta": {"steering": {"mode": "steer", "idleBehavior": "startNewTurn"}},
        })
        _wait_ready(peer)
        assert peer.response(peer.prompt(sid, "overlap"))["error"]["code"] == -32000
        (work / "go").write_text("ok")
        res = peer.response(rid)["result"]
        assert res["outcome"] == "startedNewTurn" and res["stopReason"] == "end_turn"
        assert res["usage"]["inputTokens"] == 2001
        assert updates(peer, "user_message_chunk") == []

        # Cancelling a turn started via startNewTurn resolves cleanly as cancelled.
        cancel_rid = peer.send("_session/steering", {
            "sessionId": sid,
            "prompt": [{"type": "text", "text": "cancel me"}],
            "_meta": {"steering": {"idleBehavior": "startNewTurn"}},
        })
        _wait_ready(peer)
        peer.send("session/cancel", {"sessionId": sid}, notification=True)
        cancel_res = peer.response(cancel_rid)["result"]
        assert cancel_res["outcome"] == "startedNewTurn" and cancel_res["stopReason"] == "cancelled"
        peer.close()

        # Without credentials, startNewTurn fails with -32000 just like session/prompt.
        session.write_settings({"model": "gpt-6-sol", "session_titles": "off"})
        unauth = peers()
        unauth.initialize()
        unauth_sid = unauth.new(work)
        err = unauth.response(unauth.send("_session/steering", {
            "sessionId": unauth_sid,
            "prompt": [{"type": "text", "text": "no creds"}],
            "_meta": {"steering": {"idleBehavior": "startNewTurn"}},
        }))["error"]
        assert err["code"] == -32000
    finally:
        srv.close()


def test_steering_validation_compaction_rejection_and_cancel_cleanup(peers, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    compact_entered, compact_release = threading.Event(), threading.Event()

    def slow_compact(_):
        compact_entered.set()
        compact_release.wait(5)
        return [say("compact summary")]

    srv = FakeResponses([
        [say("old context\n" + "y" * 6000)],
        slow_compact,
        [call("bash", 1, command=_wait_cmd("never"))],
        [say("clean after cancel")],
    ])
    configure_with(srv, model="gpt-6-sol", context_window=64000,
                   compaction={"enabled": False, "keep_recent_tokens": 100})
    try:
        peer = peers()
        peer.initialize()
        sid = peer.new(work)

        # Parameter and local-command validation errors return -32602.
        for params in (
            {"sessionId": "unknown", "prompt": [{"type": "text", "text": "hi"}]},
            {"sessionId": sid, "prompt": []},
            {"sessionId": sid, "prompt": [{"type": "text", "text": "hi"}], "_meta": "bad"},
            {"sessionId": sid, "prompt": [{"type": "text", "text": "hi"}], "_meta": {"steering": "bad"}},
            {"sessionId": sid, "prompt": [{"type": "text", "text": "hi"}], "_meta": {"steering": {"mode": "other"}}},
            {"sessionId": sid, "prompt": [{"type": "text", "text": "hi"}], "_meta": {"steering": {"mode": None}}},
            {"sessionId": sid, "prompt": [{"type": "text", "text": "hi"}],
             "_meta": {"steering": {"idleBehavior": "invalid"}}},
            {"sessionId": sid, "prompt": [{"type": "text", "text": "/undo"}]},
            {"sessionId": sid, "prompt": [{"type": "text", "text": "/compact"}]},
            {"sessionId": sid, "prompt": [{"type": "text", "text": "/rename title"}]},
        ):
            assert peer.response(peer.send("_session/steering", params))["error"]["code"] == -32602, params

        for params in (
            {"sessionId": "unknown", "queueId": "abc"},
            {"sessionId": sid},
            {"sessionId": sid, "queueId": ""},
            {"sessionId": sid, "text": "   "},
            {"sessionId": sid, "queueId": 123},
        ):
            assert peer.response(peer.send("_session/unqueue", params))["error"]["code"] == -32602, params

        # Steering/queuing during active /compact must be rejected with -32000.
        assert peer.response(peer.prompt(sid, "seed\n" + "x" * 12000))["result"]["stopReason"] == "end_turn"
        compact_rid = peer.prompt(sid, "/compact")
        assert compact_entered.wait(3)
        during_compact = peer.response(peer.send("_session/steering", {
            "sessionId": sid, "prompt": [{"type": "text", "text": "do not queue into compact"}],
        }))
        assert during_compact["error"]["code"] == -32000
        compact_release.set()
        assert peer.response(compact_rid)["result"]["stopReason"] == "end_turn"

        # Cancelling a turn with pending steered and queued follow-ups cancels cleanly without running them.
        run_rid = peer.prompt(sid, "long turn")
        _wait_ready(peer)
        assert peer.request("_session/steering", {
            "sessionId": sid,
            "prompt": [{"type": "text", "text": "dropped steer"}],
            "_meta": {"steering": {"mode": "steer"}},
        })["outcome"] == "injected"
        assert peer.request("_session/steering", {
            "sessionId": sid,
            "prompt": [{"type": "text", "text": "dropped queue"}],
            "_meta": {"steering": {"mode": "queue"}},
        })["outcome"] == "queued"

        peer.send("session/cancel", {"sessionId": sid}, notification=True)
        assert peer.response(run_rid)["result"]["stopReason"] == "cancelled"

        # A subsequent prompt must run cleanly without seeing the dropped messages.
        assert peer.response(peer.prompt(sid, "fresh turn"))["result"]["stopReason"] == "end_turn"
        assert len(srv.requests) == 4
        final_payload = json.dumps(srv.requests[-1])
        assert "fresh turn" in final_payload
        assert "dropped steer" not in final_payload and "dropped queue" not in final_payload
    finally:
        compact_release.set()
        srv.close()


def assert_valid_list_sessions_response(resp):
    import re
    assert set(resp) <= {"sessions", "nextCursor", "_meta"}
    assert isinstance(resp["sessions"], list)
    if "nextCursor" in resp:
        assert isinstance(resp["nextCursor"], str) and resp["nextCursor"]
    for item in resp["sessions"]:
        assert set(item) <= {"sessionId", "cwd", "title", "updatedAt", "_meta"}
        assert isinstance(item["sessionId"], str) and item["sessionId"]
        assert isinstance(item["cwd"], str) and os.path.isabs(item["cwd"])
        assert isinstance(item["updatedAt"], str)
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", item["updatedAt"]), item["updatedAt"]
        if "title" in item:
            assert isinstance(item["title"], str) and item["title"]
    try:
        from acp.schema import ListSessionsResponse
    except ImportError:
        return
    ListSessionsResponse.model_validate(resp)


def _touch_session(directory, ts):
    os.utime(directory / "session.json", (ts, ts))
    meta = directory / ".state" / "meta.json"
    if meta.is_file():
        os.utime(meta, (ts, ts))


def _make_raw_session(sid, workdir, ts, *, title=None, archived=False):
    directory = session.sessions_dir() / sid
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps({"workdir": str(workdir), "model": "offline"}) + "\n",
                                           encoding="utf-8")
    info = {"id": sid, "cwd": str(workdir), "created": "2026-01-01T00:00:00+0000", "interactive": True}
    if title is not None:
        info["title"] = title
    if archived:
        info["archived"] = True
    (directory / "session.json").write_text(json.dumps(info) + "\n", encoding="utf-8")
    _touch_session(directory, ts)
    return directory


def test_session_list_discovery_cwd_filtering_and_validation(peers, tmp_path):
    dir_a = tmp_path / "proj-a"
    dir_b = tmp_path / "proj-b"
    dir_empty = tmp_path / "proj-empty"
    for d in (dir_a, dir_b, dir_empty):
        d.mkdir()
    link_a = tmp_path / "link-a"
    link_a.symlink_to(dir_a)

    srv = FakeResponses([])
    configure_with(srv, api_base=f"{srv.url}/secret-token-path", api_key_env="SECRET_KEY_ENV")
    try:
        peer = peers()
        # Reject before initialize.
        early = peer.response(peer.send("session/list", {}))
        assert early["error"]["code"] == -32600

        peer.initialize()

        # Empty list when no sessions exist.
        empty = peer.request("session/list", {})
        assert_valid_list_sessions_response(empty)
        assert empty == {"sessions": []}

        # Create sessions via both ACP and CLI/web session.create().
        acp_titled = peer.new(dir_a)
        prompt_text(peer, acp_titled, "/rename ACP Titled")
        acp_untitled = peer.new(dir_a)

        cli_titled = session.create(dir_a, interactive=True)
        session.set_title(cli_titled, "CLI Session")

        cli_transcript = session.create(dir_b, interactive=True)
        transcript_item = {"role": "user",
                           "content": [{"type": "input_text", "text": "<context>\nenv\n</context>\n\nFirst prompt"}]}
        (cli_transcript / "transcript.json").write_text(json.dumps({"items": [transcript_item]}), encoding="utf-8")

        # Assign distinct mtimes to verify newest-first ordering deterministically.
        sroot = session.sessions_dir()
        _touch_session(sroot / acp_untitled, 1_700_000_100)
        _touch_session(cli_titled, 1_700_000_200)
        _touch_session(sroot / acp_titled, 1_700_000_300)
        _touch_session(cli_transcript, 1_700_000_400)

        listed = peer.request("session/list", {})
        assert_valid_list_sessions_response(listed)
        assert "nextCursor" not in listed
        assert [s["sessionId"] for s in listed["sessions"]] == [
            cli_transcript.name, acp_titled, cli_titled.name, acp_untitled,
        ]
        by_id = {s["sessionId"]: s for s in listed["sessions"]}
        assert by_id[cli_transcript.name]["cwd"] == str(dir_b.resolve())
        assert by_id[cli_transcript.name]["title"] == "First prompt"
        assert by_id[acp_titled]["cwd"] == str(dir_a.resolve())
        assert by_id[acp_titled]["title"] == "ACP Titled"
        assert by_id[cli_titled.name]["title"] == "CLI Session"
        assert "title" not in by_id[acp_untitled]

        # Must never leak credentials, env var names, or private URLs.
        serialized = json.dumps(listed)
        for sensitive in ("secret-token-path", "SECRET_KEY_ENV", "offline-test", srv.url):
            assert sensitive not in serialized

        # Filter by cwd (exact path and symlink resolving to the same directory).
        only_a = peer.request("session/list", {"cwd": str(dir_a)})
        assert_valid_list_sessions_response(only_a)
        assert [s["sessionId"] for s in only_a["sessions"]] == [acp_titled, cli_titled.name, acp_untitled]

        via_link = peer.request("session/list", {"cwd": str(link_a)})
        assert_valid_list_sessions_response(via_link)
        assert [s["sessionId"] for s in via_link["sessions"]] == [acp_titled, cli_titled.name, acp_untitled]

        only_b = peer.request("session/list", {"cwd": str(dir_b)})
        assert [s["sessionId"] for s in only_b["sessions"]] == [cli_transcript.name]

        # Existing unmatched directory and nonexistent absolute directory return empty lists.
        for empty_cwd in (str(dir_empty), str(tmp_path / "does-not-exist")):
            res = peer.request("session/list", {"cwd": empty_cwd})
            assert_valid_list_sessions_response(res)
            assert res == {"sessions": []}

        # Relative, empty, NUL, or non-string cwd must reject with -32602.
        for bad_cwd in ("", ".", "relative/dir", 123, True, f"{dir_a}\x00evil"):
            err = peer.response(peer.send("session/list", {"cwd": bad_cwd}))["error"]
            assert err["code"] == -32602, bad_cwd

        # A CLI-created session discovered via session/list can be loaded directly with its returned cwd.
        discovered = by_id[cli_titled.name]
        loaded = peer.request("session/load", {"sessionId": discovered["sessionId"],
                                               "cwd": discovered["cwd"], "mcpServers": []})
        assert "configOptions" in loaded
    finally:
        srv.close()


def test_session_list_pagination_and_cursor_validation(peers, tmp_path, monkeypatch):
    import base64
    from freehand import acp

    proj_a = tmp_path / "a"
    proj_b = tmp_path / "b"
    proj_a.mkdir()
    proj_b.mkdir()

    # In-process pagination tests with small page size: tie-breaking, exact boundary, concurrent insert, cwd filter.
    monkeypatch.setattr(acp, "LIST_PAGE_SIZE", 2)
    _make_raw_session("s1", proj_a, 1_700_000_100, title="One")
    _make_raw_session("s2", proj_a, 1_700_000_200, title="Two-A")
    _make_raw_session("s3", proj_a, 1_700_000_200, title="Two-B")   # same mtime as s2; s3 sorts before s2
    _make_raw_session("s4", proj_a, 1_700_000_300, title="Three")
    _make_raw_session("s5", proj_b, 1_700_000_400, title="Four-B")

    out = []
    server = acp.Server(out.append)
    server.dispatch("initialize", {"protocolVersion": 1, "clientCapabilities": {}}, 1)

    page1 = server.dispatch("session/list", {}, 2)
    assert_valid_list_sessions_response(page1)
    assert [s["sessionId"] for s in page1["sessions"]] == ["s5", "s4"]
    assert "nextCursor" in page1

    # Inserting a brand-new session mid-pagination must not duplicate items on page 2.
    _make_raw_session("s6", proj_a, 1_700_000_500, title="Brand New")
    page2 = server.dispatch("session/list", {"cursor": page1["nextCursor"]}, 3)
    assert_valid_list_sessions_response(page2)
    assert [s["sessionId"] for s in page2["sessions"]] == ["s3", "s2"]
    assert "nextCursor" in page2

    page3 = server.dispatch("session/list", {"cursor": page2["nextCursor"]}, 4)
    assert_valid_list_sessions_response(page3)
    assert [s["sessionId"] for s in page3["sessions"]] == ["s1"]
    assert "nextCursor" not in page3

    # Exact multiple of page size for proj_a (5 sessions -> 2, 2, 1; remove s1 -> 4 sessions -> 2, 2 with no cursor).
    import shutil
    shutil.rmtree(session.sessions_dir() / "s1")
    fa1 = server.dispatch("session/list", {"cwd": str(proj_a)}, 5)
    assert_valid_list_sessions_response(fa1)
    assert [s["sessionId"] for s in fa1["sessions"]] == ["s6", "s4"]
    assert "nextCursor" in fa1
    fa2 = server.dispatch("session/list", {"cwd": str(proj_a), "cursor": fa1["nextCursor"]}, 6)
    assert_valid_list_sessions_response(fa2)
    assert [s["sessionId"] for s in fa2["sessions"]] == ["s3", "s2"]
    assert "nextCursor" not in fa2

    def b64u(obj):
        return base64.urlsafe_b64encode(json.dumps(obj).encode()).decode().rstrip("=")

    bad_cursors = [
        "", 123, True, "not-a-cursor", "not base64!", "a",
        b64u({}),
        b64u({"v": 2, "t": 1.0, "id": "s1"}),
        b64u({"v": True, "t": 1.0, "id": "s1"}),
        b64u({"v": 1, "t": True, "id": "s1"}),
        b64u({"v": 1, "t": 1.0, "id": "../escape"}),
        b64u({"v": 1, "t": 1.0, "id": "s1", "extra": 1}),
    ]
    for bad in bad_cursors:
        with pytest.raises(acp.RpcError) as exc_info:
            server.dispatch("session/list", {"cursor": bad}, 99)
        assert exc_info.value.code == -32602, bad

    # End-to-end subprocess pagination exceeding the real default LIST_PAGE_SIZE (50).
    shutil.rmtree(session.sessions_dir())
    total = 55
    for idx in range(total):
        _make_raw_session(f"bulk-{idx:03d}", proj_a, 1_700_000_000 + idx, title=f"Bulk {idx}")

    peer = peers()
    peer.initialize()
    first = peer.request("session/list", {})
    assert_valid_list_sessions_response(first)
    assert len(first["sessions"]) == 50 and "nextCursor" in first
    second = peer.request("session/list", {"cursor": first["nextCursor"]})
    assert_valid_list_sessions_response(second)
    assert len(second["sessions"]) == 5 and "nextCursor" not in second
    collected = [s["sessionId"] for s in first["sessions"]] + [s["sessionId"] for s in second["sessions"]]
    assert collected == [f"bulk-{idx:03d}" for idx in reversed(range(total))]
    assert peer.response(peer.send("session/list", {"cursor": "invalid"}))["error"]["code"] == -32602


def test_session_list_skips_corrupt_symlink_unsafe_and_archived(peers, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    outside = tmp_path / "outside-session"
    outside.mkdir()
    (outside / "config.json").write_text(json.dumps({"workdir": str(work)}) + "\n", encoding="utf-8")
    (outside / "session.json").write_text(json.dumps({"id": "outside", "cwd": str(work)}) + "\n", encoding="utf-8")

    sroot = session.sessions_dir()
    _make_raw_session("good-session", work, 1_700_000_500, title="Good")
    _make_raw_session("archived-session", work, 1_700_000_600, title="Archived", archived=True)

    # Symlinked session directory.
    (sroot / "symlink-session").symlink_to(outside)
    # Unsafe directory names (hidden / leading dash).
    _make_raw_session(".hidden-session", work, 1_700_000_700, title="Hidden")
    _make_raw_session("-dash-session", work, 1_700_000_700, title="Dash")
    # Missing config.json.
    (sroot / "no-config").mkdir()
    (sroot / "no-config" / "session.json").write_text(json.dumps({"id": "no-config"}) + "\n", encoding="utf-8")
    # Corrupt config.json.
    (sroot / "corrupt-config").mkdir()
    (sroot / "corrupt-config" / "config.json").write_text("{bad json", encoding="utf-8")
    (sroot / "corrupt-config" / "session.json").write_text(json.dumps({"id": "corrupt-config"}) + "\n",
                                                           encoding="utf-8")
    # Missing / relative workdir in config.json.
    for name, cfg in (("no-workdir", {"model": "x"}), ("rel-workdir", {"workdir": "relative/path"})):
        d = sroot / name
        d.mkdir()
        (d / "config.json").write_text(json.dumps(cfg) + "\n", encoding="utf-8")
        (d / "session.json").write_text(json.dumps({"id": name}) + "\n", encoding="utf-8")
    # Missing session.json and corrupt session.json.
    (sroot / "no-session-json").mkdir()
    (sroot / "no-session-json" / "config.json").write_text(json.dumps({"workdir": str(work)}) + "\n", encoding="utf-8")
    (sroot / "corrupt-session-json").mkdir()
    (sroot / "corrupt-session-json" / "config.json").write_text(json.dumps({"workdir": str(work)}) + "\n",
                                                                encoding="utf-8")
    (sroot / "corrupt-session-json" / "session.json").write_text("{corrupt", encoding="utf-8")
    # Symlinked config.json inside an otherwise normal directory.
    (sroot / "symlink-config").mkdir()
    (sroot / "symlink-config" / "config.json").symlink_to(outside / "config.json")
    (sroot / "symlink-config" / "session.json").write_text(json.dumps({"id": "symlink-config"}) + "\n",
                                                           encoding="utf-8")
    # Stray regular file in sessions root.
    (sroot / "stray-file").write_text("not a dir", encoding="utf-8")

    peer = peers()
    peer.initialize()
    res = peer.request("session/list", {})
    assert_valid_list_sessions_response(res)
    assert [s["sessionId"] for s in res["sessions"]] == ["good-session"]
    assert res["sessions"][0]["title"] == "Good"


def test_mid_turn_credit_exhaustion_returns_usage_limit_error_without_stalling(peers, tmp_path):
    from http.server import BaseHTTPRequestHandler
    from fakes import send_json, send_sse, stream_events
    from test_runtime import serve

    hits = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            hits.append(1)
            if len(hits) == 1:
                resp = {"id": "r1", "status": "completed", "model": "offline",
                        "output": [call("bash", 1, command="printf mid-turn-ok")],
                        "usage": {"input_tokens": 10, "output_tokens": 5}}
                send_sse(self, stream_events(resp))
            elif len(hits) == 2:
                send_json(self, 429, {"error": {
                    "message": "model_cooldown: All credentials for model gpt-6.3-astra are cooling down sk-leak",
                    "type": "rate_limit_error", "code": "rate_limit_exceeded",
                }}, {"Retry-After": "5391"})
            else:
                resp = {"id": "r3", "status": "completed", "model": "offline",
                        "output": [say("recovered")], "usage": {"input_tokens": 10, "output_tokens": 5}}
                send_sse(self, stream_events(resp))

    server, url = serve(Handler)
    try:
        session.write_settings({"api_base": url, "provider": "openai-responses", "api_key_env": "ACP_TEST_KEY",
                                "model": "offline", "session_titles": "off"})
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        reply = peer.response(peer.prompt(sid, "do work"))
        assert len(hits) == 2
        assert reply["error"]["code"] == -32000
        assert reply["error"]["data"] == {"reason": "usage_limit"}
        msg = reply["error"]["message"]
        assert "no credit or quota left" in msg and "1h 30m" in msg and "HTTP 429" in msg
        # the provider's body stays out of the client-visible error, as for every other ACP failure
        assert "model_cooldown" not in msg and "sk-leak" not in msg and "127.0.0.1" not in msg
        chunks = "".join(u["content"]["text"] for u in updates(peer, "agent_message_chunk"))
        assert "Retrying" not in chunks
        assert peer.response(peer.prompt(sid, "try again"))["result"]["stopReason"] == "end_turn"
    finally:
        server.shutdown()
        server.server_close()


def test_long_retry_after_in_acp_fails_fast_as_usage_limit(peers, tmp_path):
    from test_failures import failing
    from test_runtime import serve

    hits = []
    body = {"error": {"code": "rate_limit_exceeded", "message": "Rate limit exceeded"}}
    server, url = serve(failing(429, body, hits, headers={"Retry-After": "120"}))
    try:
        session.write_settings({"api_base": url, "provider": "openai-responses", "api_key_env": "ACP_TEST_KEY",
                                "model": "offline", "session_titles": "off"})
        peer = peers()
        peer.initialize()
        sid = peer.new(tmp_path)
        reply = peer.response(peer.prompt(sid, "hi"))
        assert len(hits) == 1
        assert reply["error"]["code"] == -32000
        assert reply["error"]["data"] == {"reason": "usage_limit"}
        assert "retry after 2m" in reply["error"]["message"]
        assert "Rate limit exceeded" not in reply["error"]["message"]
    finally:
        server.shutdown()
        server.server_close()


def test_internal_controller_exception_is_not_echoed_over_acp(tmp_path):
    from types import SimpleNamespace
    from freehand.acp import Conversation

    worker = threading.Thread(target=lambda: None)
    worker.start()
    ctl = SimpleNamespace(dir=tmp_path, listeners=[], worker=worker, pending={},
                          agent=SimpleNamespace(cfg={"api_key_env": None, "auth": "none"}),
                          send=lambda text, images: None)
    conv = Conversation(ctl, None, lambda msg: None)
    conv._turn_usage = lambda start: {}
    # an HTTP status inside an exception repr must not be mistaken for a classified provider failure
    conv.event({"type": "turn_end", "status": "error", "internal_error": True,
                "summary": "RuntimeError('HTTP 401 private-provider-credential')"})
    finish = []
    conv._watch_turn(7, {}, lambda rid, reply: finish.append((rid, reply)))
    conv.finished.join(5)
    assert finish == [(7, {"error": {"code": -32603,
                                     "message": "The Freehand turn failed due to an internal error."}})]
