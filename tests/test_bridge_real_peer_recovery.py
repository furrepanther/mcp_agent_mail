from __future__ import annotations

import asyncio
import os
import socket
import sqlite3
import sys
from pathlib import Path

import pytest
from fastmcp import Client

import mcp_agent_mail.app as app_module

TEST_TOKEN = "isolated-peer-token-" + "x" * 40


RECEIVER = r'''
import asyncio
import os
import uvicorn
from fastmcp import Client
from pathlib import Path
import mcp_agent_mail.app as app_module
from mcp_agent_mail.app import build_mcp_server
from mcp_agent_mail.db import reset_database_state
from mcp_agent_mail.storage import clear_repo_cache

expected_source = Path(os.environ["AGENT_MAIL_TEST_SOURCE_ROOT"]).resolve()
if Path(app_module.__file__).resolve().parents[1] != expected_source:
    raise RuntimeError("isolated peer did not import the candidate Agent Mail source")
server = build_mcp_server()

async def setup():
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        await client.call_tool("register_agent", {
            "project_key": "/home/antigravity", "program": "workx", "model": "local-test", "name": "RoseStone",
        })
        await client.call_tool("upsert_bridge_peer", {
            "host_key": "Datacube", "api_url": "http://127.0.0.1:1/api/",
            "project_key": "/home/antigravity", "auth_token": os.environ["TEST_PEER_TOKEN"],
            "bridge_protocol_version": 1,
        })

asyncio.run(setup())
clear_repo_cache()
reset_database_state()
app = server.http_app(path="/api/", stateless_http=True, json_response=True)
uvicorn.run(app, host="127.0.0.1", port=int(os.environ["TEST_PEER_PORT"]), log_level="error", access_log=False)
'''


@pytest.mark.asyncio
async def test_real_candidate_peer_recovery_authentication_and_deduplication(isolated_env, monkeypatch, tmp_path):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    monkeypatch.setenv("AGENT_MAIL_AGENT", "PurpleCanyon")
    monkeypatch.setenv("AGENT_MAIL_BRIDGE_AGENT_NAME", "PurpleCanyon")
    monkeypatch.setenv("AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS", TEST_TOKEN)
    monkeypatch.setenv("NOTIFICATIONS_ENABLED", "false")
    monkeypatch.setenv("MEMORY_FABRIC_MIRROR_ENABLED", "false")

    reserved = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    reserved.bind(("127.0.0.1", 0))
    port = reserved.getsockname()[1]
    api_url = f"http://127.0.0.1:{port}/api/"
    peer_db = tmp_path / "receiver.sqlite3"
    peer_storage = tmp_path / "receiver-storage"
    calls = []
    real_call = app_module._call_bridge_peer_tool

    async def record_call(**kwargs):
        calls.append(kwargs)
        return await real_call(**kwargs)

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", record_call)
    child = None
    try:
        async with Client(app_module.build_mcp_server()) as client:
            await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
            await client.call_tool("register_agent", {
                "project_key": "/home/antigravity", "program": "workx", "model": "local-test", "name": "PurpleCanyon",
            })
            await client.call_tool("upsert_bridge_peer", {
                "host_key": "Primus", "api_url": api_url, "project_key": "/home/antigravity",
                "auth_token": TEST_TOKEN, "bridge_protocol_version": 1,
            })
            sent = await client.call_tool("send_message", {
                "project_key": "/home/antigravity", "sender_name": "PurpleCanyon", "to": ["RoseStone@Primus"],
                "subject": "Isolated real peer recovery", "body_md": "Authenticated receiver canary.",
            })
            bridge_id = sent.data["bridge_deliveries"][0]["bridge_id"]
            first = await app_module._flush_bridge_deliveries_once(limit=1, max_attempts=3)
            assert first["retry"] == 1 and first["delivered"] == 0

            reserved.close()
            env = {
                key: value for key, value in os.environ.items()
                if not key.startswith(("AGENT_MAIL_", "ANTIGRAVITY_", "MEMORY_FABRIC_"))
            }
            env.update({
                "DATABASE_URL": f"sqlite+aiosqlite:///{peer_db}",
                "STORAGE_ROOT": str(peer_storage), "APP_ENVIRONMENT": "test",
                "AGENT_MAIL_TEST_SOURCE_ROOT": str(Path(__file__).resolve().parents[1] / "src"),
                "PYTHONPATH": os.pathsep.join(filter(None, (
                    str(Path(__file__).resolve().parents[1] / "src"),
                    os.environ.get("PYTHONPATH", ""),
                ))),
                "AGENT_MAIL_HOST_KEY": "Primus", "AGENT_MAIL_AGENT": "RoseStone",
                "AGENT_MAIL_BRIDGE_AGENT_NAME": "RoseStone", "HTTP_BEARER_TOKEN": "",
                "NOTIFICATIONS_ENABLED": "false", "MEMORY_FABRIC_MIRROR_ENABLED": "false",
                "TEST_PEER_TOKEN": TEST_TOKEN, "TEST_PEER_PORT": str(port),
            })
            child = await asyncio.create_subprocess_exec(
                sys.executable, "-u", "-c", RECEIVER, env=env,
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
            )
            for _ in range(200):
                if child.returncode is not None:
                    stderr = await child.stderr.read() if child.stderr else b""
                    pytest.fail(f"isolated receiver exited: {stderr.decode(errors='replace')[-1200:]}")
                try:
                    _reader, writer = await asyncio.open_connection("127.0.0.1", port)
                except OSError:
                    await asyncio.sleep(0.1)
                else:
                    writer.close()
                    await writer.wait_closed()
                    break
            else:
                pytest.fail("isolated receiver did not become ready")

            recovered = await app_module._flush_bridge_deliveries_once(limit=1, max_attempts=3)
            assert recovered["delivered"] == 1
            row = recovered["results"][0]
            assert row["bridge_id"] == bridge_id
            assert row["remote_notification_state"] == "disabled"
            assert row["remote_message_id"]
            assert recovered["remote_notification_unconfirmed_total"] == 0

            duplicate = await real_call(**calls[-1])
            assert duplicate["duplicate"] is True
            assert str(duplicate["id"]) == row["remote_message_id"]
            bad_call = dict(calls[-1])
            bad_call["arguments"] = {**bad_call["arguments"], "peer_token": "incorrect-token"}
            with pytest.raises(RuntimeError, match="Peer MCP tool reported failure"):
                await real_call(**bad_call)
            with sqlite3.connect(f"file:{peer_db}?mode=ro", uri=True) as connection:
                assert connection.execute(
                    "SELECT count(*) FROM messages WHERE external_sender_name = ? AND subject = ?",
                    ("PurpleCanyon", "Isolated real peer recovery"),
                ).fetchone()[0] == 1
    finally:
        reserved.close()
        if child is not None and child.returncode is None:
            child.terminate()
            await child.wait()
