from __future__ import annotations

import contextlib
import json

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from fastmcp.tools.tool import FunctionTool

from mcp_agent_mail import config as _config
from mcp_agent_mail.app import build_mcp_server
from mcp_agent_mail.utils import slugify


def _tool_rows(result):
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        rows = structured.get("result")
        if isinstance(rows, list):
            return rows

    def unwrap(value):
        seen = set()
        while hasattr(value, "root") and id(value) not in seen:
            seen.add(id(value))
            value = value.root
        return value

    data = unwrap(getattr(result, "data", None))
    if isinstance(data, list):
        return [unwrap(item) for item in data]
    return [data] if data is not None else []


@pytest.mark.asyncio
async def test_contact_blocked_and_contacts_only(isolated_env, monkeypatch):
    # Ensure contact enforcement is enabled (it is by default, but be explicit)
    monkeypatch.setenv("CONTACT_ENFORCEMENT_ENABLED", "true")
    with contextlib.suppress(Exception):
        _config.clear_settings_cache()

    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/backend"})
        registration_tokens = {}
        for name in ("GreenCastle", "BlueLake"):
            registered = await client.call_tool(
                "register_agent",
                {"project_key": "Backend", "program": "codex", "model": "gpt-5", "name": name},
            )
            registration_tokens[name] = registered.data["registration_token"]

        # Beta blocks all
        await client.call_tool(
            "set_contact_policy", {"project_key": "Backend", "agent_name": "BlueLake", "policy": "block_all", "registration_token": registration_tokens["BlueLake"]}
        )
        with pytest.raises(ToolError) as excinfo:
            await client.call_tool(
                "send_message",
                {
                    "project_key": "Backend",
                    "sender_name": "GreenCastle",
                    "to": ["BlueLake"],
                    "subject": "Hi",
                    "body_md": "ping",
                    "sender_token": registration_tokens["GreenCastle"],
                },
            )
        assert "Recipient is not accepting messages" in str(excinfo.value)

        # Beta requires contacts_only
        await client.call_tool(
            "set_contact_policy",
            {"project_key": "Backend", "agent_name": "BlueLake", "policy": "contacts_only", "registration_token": registration_tokens["BlueLake"]},
        )
        with pytest.raises(ToolError, match="Contact requests are pending"):
            await client.call_tool(
                "send_message",
                {
                    "project_key": "Backend",
                    "sender_name": "GreenCastle",
                    "to": ["BlueLake"],
                    "subject": "Hi",
                    "body_md": "ping",
                    "sender_token": registration_tokens["GreenCastle"],
                },
            )
        contacts = await client.call_tool(
            "list_contacts",
            {"project_key": "Backend", "agent_name": "GreenCastle", "registration_token": registration_tokens["GreenCastle"]},
        )
        assert any(item["to"] == "BlueLake" and item["status"] == "pending" for item in _tool_rows(contacts))
        await client.call_tool(
            "respond_contact",
            {
                "project_key": "Backend",
                "to_agent": "BlueLake",
                "from_agent": "GreenCastle",
                "accept": True,
                "registration_token": registration_tokens["BlueLake"],
            },
        )
        r2 = await client.call_tool(
            "send_message",
            {
                "project_key": "Backend",
                "sender_name": "GreenCastle",
                "to": ["BlueLake"],
                "subject": "Hi",
                "body_md": "ping",
                "sender_token": registration_tokens["GreenCastle"],
            },
        )
        deliveries = r2.data.get("deliveries") or []
        assert deliveries and deliveries[0]["payload"]["subject"] == "Hi"


@pytest.mark.asyncio
async def test_contact_auto_allows_file_reservation_overlap(isolated_env, monkeypatch):
    # contacts_only with overlapping file reservations should auto-allow
    monkeypatch.setenv("CONTACT_ENFORCEMENT_ENABLED", "true")
    with contextlib.suppress(Exception):
        _config.clear_settings_cache()

    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/backend"})
        await client.call_tool(
            "register_agent",
            {"project_key": "Backend", "program": "codex", "model": "gpt-5", "name": "GreenCastle"},
        )
        await client.call_tool(
            "register_agent",
            {"project_key": "Backend", "program": "codex", "model": "gpt-5", "name": "BlueLake"},
        )
        await client.call_tool(
            "set_contact_policy", {"project_key": "Backend", "agent_name": "BlueLake", "policy": "contacts_only"}
        )

        # Overlapping file reservations: Alpha holds src/*, Beta holds src/app.py
        g1 = await client.call_tool(
            "file_reservation_paths",
            {
                "project_key": "Backend",
                "agent_name": "GreenCastle",
                "paths": ["src/*"],
                "ttl_seconds": 600,
                "exclusive": True,
            },
        )
        assert g1.data["granted"]
        g2 = await client.call_tool(
            "file_reservation_paths",
            {
                "project_key": "Backend",
                "agent_name": "BlueLake",
                "paths": ["src/app.py"],
                "ttl_seconds": 600,
                "exclusive": True,
            },
        )
        assert g2.data["granted"]

        ok = await client.call_tool(
            "send_message",
            {
                "project_key": "Backend",
                "sender_name": "GreenCastle",
                "to": ["BlueLake"],
                "subject": "Heuristic",
                "body_md": "file reservations overlap allows",
            },
        )
        assert ok.data.get("deliveries")


@pytest.mark.asyncio
async def test_cross_project_contact_and_delivery(isolated_env):
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/backend"})
        await client.call_tool("ensure_project", {"human_key": "/frontend"})
        await client.call_tool(
            "register_agent",
            {"project_key": "Backend", "program": "codex", "model": "gpt-5", "name": "GreenCastle"},
        )
        await client.call_tool(
            "register_agent",
            {"project_key": "Frontend", "program": "codex", "model": "gpt-5", "name": "BlueLake"},
        )

        await client.call_tool(
            "request_contact",
            {"project_key": "Backend", "from_agent": "GreenCastle", "to_agent": "project:Frontend#BlueLake"},
        )
        await client.call_tool(
            "respond_contact",
            {
                "project_key": "Frontend",
                "to_agent": "BlueLake",
                "from_agent": "GreenCastle",
                "from_project": "Backend",
                "accept": True,
            },
        )

        sent = await client.call_tool(
            "send_message",
            {
                "project_key": "Backend",
                "sender_name": "GreenCastle",
                "to": ["project:Frontend#BlueLake"],
                "subject": "XProj",
                "body_md": "hello",
            },
        )
        deliveries = sent.data.get("deliveries") or []
        assert deliveries and any(d.get("project") in {"Frontend", "/frontend"} for d in deliveries)

        # Verify appears in Frontend inbox
        inbox_blocks = await client.read_resource("resource://inbox/BlueLake?project=Frontend&limit=10")
        raw = inbox_blocks[0].text if inbox_blocks else "{}"
        data = json.loads(raw)
        assert any(item.get("subject") == "XProj" for item in data.get("messages", []))


@pytest.mark.asyncio
async def test_macro_contact_handshake_welcome(isolated_env):
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/backend"})
        requester = await client.call_tool(
            "register_agent",
            {"project_key": "Backend", "program": "codex", "model": "gpt-5", "name": "GreenCastle"},
        )
        target_agent = await client.call_tool(
            "register_agent",
            {"project_key": "Backend", "program": "codex", "model": "gpt-5", "name": "BlueLake"},
        )

        res = await client.call_tool(
            "macro_contact_handshake",
            {
                "project_key": "Backend",
                "requester": "GreenCastle",
                "target": "BlueLake",
                "reason": "let's sync",
                "auto_accept": True,
                "requester_registration_token": requester.data["registration_token"],
                "target_registration_token": target_agent.data["registration_token"],
                "welcome_subject": "Welcome",
                "welcome_body": "nice to meet you",
            },
        )
        assert res.data.get("request")
        assert res.data.get("response")
        welcome = res.data.get("welcome_message") or {}
        # If the welcome ran, it will have deliveries
        if welcome:
            assert welcome.get("deliveries")


@pytest.mark.asyncio
async def test_macro_contact_handshake_surfaces_welcome_failure_inline(isolated_env, monkeypatch):
    original_run = FunctionTool.run

    async def fail_only_welcome(self, arguments):
        if getattr(self, "name", "") == "send_message":
            raise OSError("simulated welcome transport failure")
        return await original_run(self, arguments)

    monkeypatch.setattr(FunctionTool, "run", fail_only_welcome)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/handshake-alert"})
        registration_tokens = {}
        for name in ("GreenCastle", "BlueLake"):
            registered = await client.call_tool(
                "register_agent",
                {"project_key": "/handshake-alert", "program": "test", "model": "local-test", "name": name},
            )
            registration_tokens[name] = registered.data["registration_token"]

        result = await client.call_tool(
            "macro_contact_handshake",
            {
                "project_key": "/handshake-alert",
                "requester": "GreenCastle",
                "target": "BlueLake",
                "reason": "reliability test",
                "auto_accept": True,
                "requester_registration_token": registration_tokens["GreenCastle"],
                "target_registration_token": registration_tokens["BlueLake"],
                "welcome_subject": "Welcome",
                "welcome_body": "This send is deliberately failing.",
            },
        )

        assert result.data["request"]
        assert result.data["response"]
        assert result.data["welcome_message"]["status"] == "failed"
        assert result.data["welcome_message"]["error_type"] == "OSError"
        assert result.data["alerts"][0]["code"] == "contact_handshake_welcome_failed"


@pytest.mark.asyncio
async def test_macro_contact_handshake_does_not_create_and_auto_approve_missing_target(isolated_env):
    backend = "/data/projects/backend"
    frontend = "/data/projects/frontend"
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": backend})
        await client.call_tool("ensure_project", {"human_key": frontend})
        requester = await client.call_tool(
            "register_agent",
            {"project_key": backend, "program": "codex", "model": "gpt-5", "name": "BlueLake"},
        )

        with pytest.raises(ToolError, match="unregistered target"):
            await client.call_tool(
                "macro_contact_handshake",
                {
                    "project_key": backend,
                    "requester": "BlueLake",
                    "target": "RedDog",
                    "to_project": frontend,
                    "register_if_missing": True,
                    "program": "codex-cli",
                    "model": "gpt-5",
                    "task_description": "must not be created by a handshake",
                    "auto_accept": True,
                    "requester_registration_token": requester.data["registration_token"],
                },
            )

        agents_blocks = await client.read_resource(f"resource://agents/{slugify(frontend)}")
        raw = agents_blocks[0].text if agents_blocks else "{}"
        data = json.loads(raw)
        names = {agent.get("name") for agent in data.get("agents", [])}
        assert "RedDog" not in names


@pytest.mark.asyncio
async def test_cross_project_auto_accept_requires_target_auth_before_contact_request(isolated_env):
    source_project = "/cross-project-approval/source"
    target_project = "/cross-project-approval/target"
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": source_project})
        await client.call_tool("ensure_project", {"human_key": target_project})
        requester = await client.call_tool(
            "register_agent",
            {"project_key": source_project, "program": "test", "model": "local-test", "name": "BlueLake"},
        )
        async with Client(server) as target_client:
            await target_client.call_tool(
                "register_agent",
                {"project_key": target_project, "program": "test", "model": "local-test", "name": "PinkDog"},
            )

        with pytest.raises(ToolError, match="target_registration_token"):
            await client.call_tool(
                "macro_contact_handshake",
                {
                    "project_key": source_project,
                    "requester": "BlueLake",
                    "requester_registration_token": requester.data["registration_token"],
                    "target": "PinkDog",
                    "to_project": target_project,
                    "auto_accept": True,
                },
            )

        contacts = await client.call_tool(
            "list_contacts",
            {
                "project_key": source_project,
                "agent_name": "BlueLake",
                "registration_token": requester.data["registration_token"],
            },
        )
        assert _tool_rows(contacts) == []


@pytest.mark.asyncio
async def test_send_message_supports_at_address(isolated_env):
    backend = "/data/projects/smartedgar_mcp"
    frontend = "/data/projects/smartedgar_mcp_frontend"
    frontend_slug = slugify(frontend)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": backend})
        await client.call_tool("ensure_project", {"human_key": frontend})
        requester = await client.call_tool(
            "register_agent",
            {"project_key": backend, "program": "codex", "model": "gpt-5", "name": "BlueLake"},
        )
        target_agent = await client.call_tool(
            "register_agent",
            {"project_key": frontend, "program": "codex", "model": "gpt-5", "name": "PinkDog"},
        )

        await client.call_tool(
            "request_contact",
            {
                "project_key": backend,
                "from_agent": "BlueLake",
                "to_agent": "PinkDog",
                "to_project": frontend,
                "registration_token": requester.data["registration_token"],
            },
        )
        await client.call_tool(
            "respond_contact",
            {
                "project_key": frontend,
                "to_agent": "PinkDog",
                "from_agent": "BlueLake",
                "from_project": backend,
                "accept": True,
                "registration_token": target_agent.data["registration_token"],
            },
        )

        response = await client.call_tool(
            "send_message",
            {
                "project_key": backend,
                "sender_name": "BlueLake",
                "to": [f"PinkDog@{frontend_slug}"],
                "subject": "AT Route",
                "body_md": "hello",
                "sender_token": requester.data["registration_token"],
            },
        )
        deliveries = response.data.get("deliveries") or []
        assert deliveries and any(item.get("project") == frontend for item in deliveries)


@pytest.mark.asyncio
async def test_send_message_never_registers_an_unknown_local_recipient(isolated_env, monkeypatch):
    monkeypatch.setenv("MESSAGING_AUTO_REGISTER_RECIPIENTS", "true")
    server = build_mcp_server()
    async with Client(server) as client:
        project_key = "/no-auto-recipient-registration"
        await client.call_tool("ensure_project", {"human_key": project_key})
        sender = await client.call_tool(
            "register_agent",
            {"project_key": project_key, "program": "test", "model": "local-test", "name": "BlueLake"},
        )

        with pytest.raises(ToolError, match="not registered"):
            await client.call_tool(
                "send_message",
                {
                    "project_key": project_key,
                    "sender_name": "BlueLake",
                    "sender_token": sender.data["registration_token"],
                    "to": ["UnregisteredTarget"],
                    "subject": "Must not mint an identity",
                    "body_md": "This recipient requires explicit registration.",
                },
            )

        agents = await client.read_resource(f"resource://agents/{slugify(project_key)}")
        payload = json.loads(agents[0].text) if agents else {}
        names = {agent.get("name") for agent in payload.get("agents", [])}
        assert "UnregisteredTarget" not in names


@pytest.mark.asyncio
async def test_send_message_never_registers_an_unknown_external_recipient(isolated_env):
    source_project = "/no-auto-external-registration/source"
    target_project = "/no-auto-external-registration/target"
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": source_project})
        await client.call_tool("ensure_project", {"human_key": target_project})
        sender = await client.call_tool(
            "register_agent",
            {"project_key": source_project, "program": "test", "model": "local-test", "name": "BlueLake"},
        )

        with pytest.raises(ToolError):
            await client.call_tool(
                "send_message",
                {
                    "project_key": source_project,
                    "sender_name": "BlueLake",
                    "sender_token": sender.data["registration_token"],
                    "to": [f"UnregisteredTarget@{slugify(target_project)}"],
                    "subject": "Must not mint a remote identity",
                    "body_md": "This recipient requires explicit registration.",
                },
            )

        agents = await client.read_resource(f"resource://agents/{slugify(target_project)}")
        payload = json.loads(agents[0].text) if agents else {}
        names = {agent.get("name") for agent in payload.get("agents", [])}
        assert "UnregisteredTarget" not in names
