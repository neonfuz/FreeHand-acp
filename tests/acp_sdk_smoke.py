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
        self.commands = asyncio.Event()
        self.started = asyncio.Event()
        self.replayed = asyncio.Event()

    async def session_update(self, session_id, update, **kwargs):
        self.updates.append(update)
        if update.session_update == "available_commands_update":
            self.available_commands = list(update.available_commands)
            self.commands.set()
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
    work.mkdir()
    srv = FakeResponses([[say("SDK connected")],
                         [call("bash", 1, command="printf SDK-running; sleep 20; touch should-not-exist")],
                         [say("SDK resumed")]])
    session.write_settings({"api_base": srv.url, "model": "offline", "auth": "none", "session_titles": "off"})
    env = {k: v for k, v in os.environ.items()
           if not any(s in k for s in ("TOKEN", "API_KEY", "SECRET", "FREEHAND_SESSION"))}
    client = DemoClient()
    try:
        async with spawn_agent_process(client, sys.executable, "-m", "freehand", "acp", env=env) as (agent, _):
            hello = await agent.initialize(protocol_version=PROTOCOL_VERSION)
            assert hello.protocol_version == 1 and hello.agent_capabilities.load_session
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
            assert expected <= {c.name for c in client.available_commands}
            reply = await agent.prompt(session_id=sid, prompt=[text_block("Continue")])
            assert reply.stop_reason == "end_turn"
        print("ACP SDK 0.8.1: initialize, new, text, tool updates, actual cancellation, load and continue passed.")
    finally:
        srv.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="freehand-acp-sdk-") as temp:
        asyncio.run(asyncio.wait_for(check(Path(temp)), 30))
