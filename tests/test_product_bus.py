import json

import pytest
from fastmcp import Client

from mcp_agent_mail.app import build_mcp_server
from mcp_agent_mail.config import clear_settings_cache


@pytest.mark.asyncio
async def test_ensure_product_and_link_project(isolated_env, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("WORKTREES_ENABLED", "1")
    clear_settings_cache()
    async with Client(build_mcp_server()) as client:
        product = await client.call_tool("ensure_product", {"product_key": "release", "name": "Release"})
        uid = product.data["product_uid"]
        project = await client.call_tool("ensure_project", {"human_key": str(tmp_path)})
        slug = project.data["slug"]
        link = await client.call_tool("products_link", {"product_key": uid, "project_key": slug})
        assert link.data["linked"] is True

        blocks = await client.read_resource(f"resource://product/{uid}")
        payload = json.loads(blocks[0].text)
        assert any(project["slug"] == slug for project in payload["projects"])
