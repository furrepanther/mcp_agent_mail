from __future__ import annotations

import json

import pytest
from fastmcp import Client

from mcp_agent_mail.app import build_mcp_server


@pytest.mark.asyncio
async def test_core_resources(isolated_env):
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/backend"})
        await client.call_tool(
            "register_agent",
            {"project_key": "Backend", "program": "codex", "model": "gpt-5", "name": "BlueLake"},
        )
        msg = await client.call_tool(
            "send_message",
            {"project_key": "Backend", "sender_name": "BlueLake", "to": ["BlueLake"], "subject": "R1", "body_md": "b"},
        )
        payload = (msg.data.get("deliveries") or [{}])[0].get("payload", {})
        mid = payload.get("id") or 1
        # config
        cfg = await client.read_resource("resource://config/environment")
        assert cfg
        # projects
        projs = await client.read_resource("resource://projects")
        assert projs
        # project specific
        proj = await client.read_resource("resource://project/backend")
        assert proj
        # message
        mres = await client.read_resource(f"resource://message/{mid}?project=Backend")
        assert mres
        # inbox
        ires = await client.read_resource("resource://inbox/BlueLake?project=Backend&limit=5")
        assert ires


@pytest.mark.asyncio
async def test_default_and_explicit_resource_format(isolated_env):
    async with Client(build_mcp_server()) as client:
        for path in ("config/environment", "projects", "tooling/directory", "tooling/schemas", "tooling/locks", "tooling/metrics"):
            uri = f"resource://{path}"
            default = await client.read_resource(uri)
            explicit = await client.read_resource(f"{uri}?format=json")
            assert default[0].mimeType == explicit[0].mimeType == "application/json"
            default_payload = json.loads(default[0].text)
            explicit_payload = json.loads(explicit[0].text)
            if isinstance(default_payload, dict):
                assert default_payload.keys() == explicit_payload.keys()
            else:
                assert default_payload == explicit_payload
