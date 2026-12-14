"""Independent ACP 0.8.1 SDK check; run with `uv run --with agent-client-protocol==0.8.1 python tests/acp_sdk_smoke.py`.

This is deliberately outside pytest collection: the SDK is not a Freehand production or test-suite dependency.
All model requests are sent to the offline fixture in a temporary FREEHAND_HOME.
"""
from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path

from acp import PROTOCOL_VERSION, Client, spawn_agent_process, text_block

from fakes import FakeResponses, call, say


class DemoClient(Client):
    def __init__(self):
        self.updates = []
        self.available_commands = []
        self.session_info = {}
        self.commands = asyncio.Event()
        self.info_seen = asyncio.Event()
        self.started = asyncio.Event()
        self.replayed = asyncio.Event()

    async def session_update(self, session_id, update, **kwargs):
        self.updates.append((session_id, update))
        if update.session_update == "available_commands_update":
            self.available_commands = list(update.available_commands)
            self.commands.set()
        if update.session_update == "session_info_update":
            self.session_info[session_id] = update
            self.info_seen.set()
        if update.session_update == "tool_call_update":
            if any(getattr(getattr(item, "content", None), "text", "") == "SDK-running"
                   for item in (update.content or [])):
                self.started.set()
        if update.session_update == "user_message_chunk":
            self.replayed.set()


async def check(root: Path):
    from freehand import session
    os.environ["FREEHAND_HOME"] = str(root / "home")
    work = root / "work"
    worktree = root / "worktree"
    work.mkdir()
    worktree.mkdir()
    srv = FakeResponses([[say("SDK connected")],
                         [call("bash", 1, command="printf SDK-running; sleep 20; touch should-not-exist")],
                         [say("SDK resumed")],
                         [say("SDK forked")]])
    session.write_settings({"api_base": srv.url, "model": "offline", "auth": "none", "session_titles": "off"})
    env = {k: v for k, v in os.environ.items()
           if not any(s in k for s in ("TOKEN", "API_KEY", "SECRET", "FREEHAND_SESSION"))}
    client = DemoClient()
    try:
        async with spawn_agent_process(client, sys.executable, "-m", "freehand", "acp", env=env) as (agent, _):
            hello = await agent.initialize(protocol_version=PROTOCOL_VERSION)
            caps = hello.agent_capabilities
            assert hello.protocol_version == 1 and caps.load_session
            assert caps.session_capabilities.fork is not None and caps.session_capabilities.resume is not None
            assert caps.session_capabilities.list is not None
            opened = await agent.new_session(cwd=str(work), mcp_servers=[])
            sid = opened.session_id
            opt_ids = {o.root.id: o.root for o in (opened.config_options or [])}
            assert "model" in opt_ids and "compaction" in opt_ids and "connection" not in opt_ids
            assert opt_ids["compaction"].current_value == "off"
            toggled = await agent.set_config_option(config_id="compaction", session_id=sid, value="auto")
            assert {o.root.id: o.root.current_value for o in toggled.config_options}["compaction"] == "auto"
            await agent.set_config_option(config_id="compaction", session_id=sid, value="off")
            await asyncio.wait_for(client.commands.wait(), 5)
            expected = {"compact", "undo", "diff", "status", "usage", "rename", "skills", "mcp", "help",
                        "init", "review"}
            assert expected <= {c.name for c in client.available_commands}
            reply = await agent.prompt(session_id=sid, prompt=[text_block("Say hello")])
            assert reply.stop_reason == "end_turn"
            await agent.prompt(session_id=sid, prompt=[text_block("/rename SDK Smoke")])
            await asyncio.wait_for(client.info_seen.wait(), 5)
            assert client.session_info[sid].title == "SDK Smoke" and client.session_info[sid].updated_at
            pending = asyncio.create_task(agent.prompt(session_id=sid, prompt=[text_block("Run a long command")]))
            await asyncio.wait_for(client.started.wait(), 5)
            await agent.cancel(session_id=sid)
            assert (await asyncio.wait_for(pending, 5)).stop_reason == "cancelled"
            assert not (work / "should-not-exist").exists()
        client = DemoClient()
        async with spawn_agent_process(client, sys.executable, "-m", "freehand", "acp", env=env) as (agent, _):
            await agent.initialize(protocol_version=PROTOCOL_VERSION)
            await agent.load_session(cwd=str(work), session_id=sid, mcp_servers=[])
            await asyncio.wait_for(client.replayed.wait(), 5)
            await asyncio.wait_for(client.commands.wait(), 5)
            await asyncio.wait_for(client.info_seen.wait(), 5)
            assert client.session_info[sid].title == "SDK Smoke"
            assert expected <= {c.name for c in client.available_commands}
            reply = await agent.prompt(session_id=sid, prompt=[text_block("Continue")])
            assert reply.stop_reason == "end_turn"
            client.info_seen.clear()
            forked = await agent.fork_session(cwd=str(worktree), session_id=sid)
            assert forked.session_id != sid and forked.config_options
            await asyncio.wait_for(client.info_seen.wait(), 5)
            assert client.session_info[forked.session_id].title == "SDK Smoke (branch)"
            reply = await agent.prompt(session_id=forked.session_id, prompt=[text_block("From fork")])
            assert reply.stop_reason == "end_turn"
        client = DemoClient()
        async with spawn_agent_process(client, sys.executable, "-m", "freehand", "acp", env=env) as (agent, _):
            await agent.initialize(protocol_version=PROTOCOL_VERSION)
            resumed = await agent.resume_session(cwd=str(work), session_id=sid)
            assert resumed.config_options
            await asyncio.wait_for(client.commands.wait(), 5)
            await asyncio.wait_for(client.info_seen.wait(), 5)
            assert not client.replayed.is_set()
            assert client.session_info[sid].title == "SDK Smoke"
            listed_all = await agent.list_sessions()
            by_id = {s.session_id: s for s in listed_all.sessions}
            assert {sid, forked.session_id} <= set(by_id)
            assert by_id[sid].title == "SDK Smoke" and by_id[sid].cwd == str(work.resolve())
            assert by_id[sid].updated_at
            listed_work = await agent.list_sessions(cwd=str(work))
            assert [s.session_id for s in listed_work.sessions] == [sid]
            listed_wt = await agent.list_sessions(cwd=str(worktree))
            assert [s.session_id for s in listed_wt.sessions] == [forked.session_id]
        print("ACP SDK 0.8.1: initialize, new, list, text, tool updates, cancel, load, resume, fork and info passed.")
    finally:
        srv.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="freehand-acp-sdk-") as temp:
        asyncio.run(asyncio.wait_for(check(Path(temp)), 30))
