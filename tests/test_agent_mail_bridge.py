from __future__ import annotations

import asyncio
import hashlib
import json
import socket
import sqlite3
from datetime import timedelta

import pytest
from fastmcp import Client as FastMCPClient
from fastmcp.exceptions import ToolError
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError

import mcp_agent_mail.app as app_module
from mcp_agent_mail.app import build_mcp_server
from mcp_agent_mail.db import ensure_schema, get_session
from mcp_agent_mail.models import AgentMailBridgeDelivery, AgentMailPeer, Message


def _test_bridge_peer_token(host_key: str) -> str:
    """Stable test-only secret; production always receives a provisioned token."""
    return f"bridge-test-token:{host_key.strip().casefold()}"


def test_bridge_token_lookup_rejects_unscoped_fallback(monkeypatch):
    monkeypatch.delenv("AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS", raising=False)
    monkeypatch.delenv("ANTIGRAVITY_AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS", raising=False)
    monkeypatch.setenv("AGENT_MAIL_BRIDGE_PEER_TOKEN", "shared-secret-must-not-be-used")
    monkeypatch.setenv("ANTIGRAVITY_AGENT_MAIL_BRIDGE_PEER_TOKEN", "legacy-shared-secret")

    assert app_module._bridge_outbound_peer_token("Primus") == ""

    monkeypatch.setenv("AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS", "primus-scoped-secret")
    assert app_module._bridge_outbound_peer_token("Primus") == "primus-scoped-secret"


async def _ensure_trusted_bridge_test_peer(host_key: str) -> None:
    """Configure only the isolated test database, preserving explicit test peers."""
    await ensure_schema()
    token = _test_bridge_peer_token(host_key)
    async with get_session() as session:
        result = await session.execute(
            select(AgentMailPeer).where(func.lower(AgentMailPeer.host_key) == host_key.lower())
        )
        peer = result.scalars().first()
        if peer is None:
            peer = AgentMailPeer(
                host_key=host_key,
                display_name=host_key,
                auth_token_hash=app_module._hash_bridge_token(token),
                bridge_protocol_version=1,
            )
            session.add(peer)
        elif not peer.auth_token_hash:
            peer.auth_token_hash = app_module._hash_bridge_token(token)
            session.add(peer)
        await session.commit()


class BridgeTestClient(FastMCPClient):
    """Use an actual configured peer/token for ordinary inbound-bridge tests.

    The production handler is fail-closed.  This test transport fixture creates
    peer state only in the per-test SQLite database; it does not patch or bypass
    application authentication.  Negative tests use ``FastMCPClient`` directly.
    """

    async def call_tool(self, name, arguments=None, *args, **kwargs):
        if name == "bridge_receive_message":
            payload = arguments if isinstance(arguments, dict) else dict(arguments or {})
            source_host = str(payload.get("source_host") or "").strip()
            if source_host:
                await _ensure_trusted_bridge_test_peer(source_host)
                payload.setdefault("peer_token", _test_bridge_peer_token(source_host))
            arguments = payload
        return await super().call_tool(name, arguments, *args, **kwargs)


Client = BridgeTestClient


def _tool_list(result):
    if hasattr(result, "structured_content") and isinstance(result.structured_content, dict):
        structured = result.structured_content.get("result")
        if isinstance(structured, list):
            return structured
    return list(getattr(result, "data", result))


@pytest.mark.asyncio
async def test_name_at_host_queues_remote_delivery(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    monkeypatch.setenv("AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS", "secret")
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/Antigravity"})
        await client.call_tool(
            "upsert_bridge_peer",
            {"host_key": "Primus", "auth_token": "secret", "bridge_protocol_version": 1},
        )
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/Antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": "PurpleCanyon",
            },
        )

        sent = await client.call_tool(
            "send_message",
            {
                "project_key": "/home/Antigravity",
                "sender_name": "PurpleCanyon",
                "to": ["RoseStone@Primus"],
                "subject": "Bridge smoke",
                "body_md": "queued body",
                "thread_id": "bridge-smoke",
                "topic": "cross-system",
            },
        )

        assert sent.data["remote_delivery_state"] == "queued_remote"
        bridge = sent.data["bridge_deliveries"][0]
        assert bridge["source_host"] == "Datacube"
        assert bridge["dest_host"] == "Primus"
        assert bridge["dest_agent"] == "RoseStone"
        assert bridge["status"] == "queued"

        identities = await client.call_tool(
            "list_identities",
            {"project_key": "/home/Antigravity", "include_remote": True},
        )
        assert any(
            item["host_key"] == "Primus" and item["agent_name"] == "RoseStone"
            for item in identities.data["remote"]
        )


@pytest.mark.asyncio
async def test_outbound_bridge_refuses_missing_peer_token_before_queue(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    monkeypatch.delenv("AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS", raising=False)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/Antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/Antigravity",
                "program": "codex",
                "model": "local",
                "name": "PurpleCanyon",
            },
        )
        await client.call_tool(
            "upsert_bridge_peer",
            {"host_key": "Primus", "auth_token": "secret", "bridge_protocol_version": 1},
        )
        rejected = await client.call_tool_mcp(
            "send_message",
            {
                "project_key": "/home/Antigravity",
                "sender_name": "PurpleCanyon",
                "to": ["RoseStone@Primus"],
                "subject": "Must not queue without auth",
                "body_md": "missing outbound token",
            },
        )
        error_text = " ".join(getattr(content, "text", "") for content in rejected.content)
        deliveries = await client.call_tool("list_bridge_deliveries", {"dest_host": "Primus"})

    assert rejected.isError is True
    assert "No outbound peer token is configured" in error_text
    assert deliveries.data == []


@pytest.mark.asyncio
async def test_reply_to_bridged_message_routes_to_remote_sender_and_preserves_thread(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    monkeypatch.setenv("AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS", "secret")
    calls = []

    async def fake_call_bridge_peer_tool(**kwargs):
        calls.append(kwargs)
        return {"id": 4243}

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", fake_call_bridge_peer_tool)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/Antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/Antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": "PurpleCanyon",
            },
        )
        await client.call_tool(
            "upsert_bridge_peer",
            {
                "host_key": "Primus",
                "api_url": "http://127.0.0.1:18766/api/",
                "project_key": "/peer-default-project",
                "auth_token": "secret",
                "bridge_protocol_version": 1,
            },
        )
        inbound = await client.call_tool(
            "bridge_receive_message",
            {
                "project_key": "/home/Antigravity",
                "to": ["PurpleCanyon"],
                "subject": "Remote work order",
                "body_md": "Please verify the bridge reply path.",
                "source_host": "Primus",
                "source_agent": "RoseStone",
                "peer_token": "secret",
                "source_project_key": "/remote-origin-project",
                "external_message_id": "primus-42",
                "external_thread_id": "primus-thread-42",
                "bridge_dedupe_id": "primus:42:datacube",
            },
        )

        reply_body = "Bridge reply repaired: human-readable evidence is attached to the original thread."
        replied = await client.call_tool(
            "reply_message",
            {
                "project_key": "/home/Antigravity",
                "message_id": inbound.data["id"],
                "sender_name": "PurpleCanyon",
                "body_md": reply_body,
            },
        )

        assert replied.data["reply_to"] == inbound.data["id"]
        assert replied.data["thread_id"] == "primus-thread-42"
        assert replied.data["remote_delivery_state"] == "queued_remote"
        bridge = replied.data["bridge_deliveries"][0]
        assert bridge["dest_host"] == "Primus"
        assert bridge["dest_agent"] == "RoseStone"
        assert bridge["dest_project_key"] == "/remote-origin-project"

        flushed = await client.call_tool("flush_bridge_deliveries", {"dest_host": "Primus", "limit": 1})
        assert flushed.data["delivered"] == 1
        assert calls[0]["tool_name"] == "bridge_receive_message"
        args = calls[0]["arguments"]
        assert args["to"] == ["RoseStone"]
        assert args["project_key"] == "/remote-origin-project"
        assert args["body_md"] == reply_body
        assert args["external_thread_id"] == "primus-thread-42"


@pytest.mark.asyncio
async def test_reply_to_bridged_message_without_remote_project_fails_closed(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/Antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/Antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": "PurpleCanyon",
            },
        )
        await client.call_tool(
            "upsert_bridge_peer",
            {
                "host_key": "Primus",
                "api_url": "http://127.0.0.1:18766/api/",
                "project_key": "/peer-default-project",
                "auth_token": "secret",
                "bridge_protocol_version": 1,
            },
        )
        rejected = await client.call_tool_mcp(
            "bridge_receive_message",
            {
                "project_key": "/home/Antigravity",
                "to": ["PurpleCanyon"],
                "subject": "Remote work order without project provenance",
                "body_md": "This input intentionally omits source_project_key.",
                "source_host": "Primus",
                "source_agent": "RoseStone",
                "peer_token": "secret",
                "external_message_id": "primus-missing-project",
                "external_thread_id": "primus-thread-missing-project",
                "bridge_dedupe_id": "primus:missing-project:datacube",
            },
        )
        error_text = " ".join(getattr(content, "text", "") for content in rejected.content)
        assert rejected.isError is True
        assert "source_project_key is required" in error_text


@pytest.mark.asyncio
async def test_reply_to_cross_system_envelope_without_provenance_fails_closed(isolated_env, monkeypatch):
    """A local relay wrapper must never turn a remote reply into local mail."""
    error_types = []

    def capture_tool_error(_tool_name, error):
        error_types.append(error.error_type)

    monkeypatch.setattr(app_module, "_record_tool_error", capture_tool_error)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/Antigravity"})
        registrations = {}
        for name, program in (("PurpleCanyon", "codex-cli"), ("BlueLake", "test-agent")):
            registrations[name] = await client.call_tool(
                "register_agent",
                {
                    "project_key": "/home/Antigravity",
                    "program": program,
                    "model": "test",
                    "name": name,
                },
            )
        await client.call_tool(
            "set_contact_policy",
            {
                "project_key": "/home/Antigravity",
                "agent_name": "PurpleCanyon",
                "policy": "open",
                "registration_token": registrations["PurpleCanyon"].data["registration_token"],
            },
        )

        inbound = await client.call_tool(
            "send_message",
            {
                "project_key": "/home/Antigravity",
                "sender_name": "BlueLake",
                "to": ["PurpleCanyon"],
                "subject": "Mirrored remote work order",
                "body_md": (
                    "<!-- ag-bridge-id: primus:test-legacy-wrapper -->\n"
                    "Cross-system request from Primus agent `RoseStone` to `PurpleCanyon`."
                ),
                "topic": "cross-system",
            },
        )
        inbound_message_id = inbound.data["deliveries"][0]["payload"]["id"]
        async with get_session() as session:
            before_result = await session.execute(text("SELECT COUNT(*) FROM messages"))
            message_count_before = int(before_result.scalar_one())

        reply = await client.call_tool_mcp(
            "reply_message",
            {
                "project_key": "/home/Antigravity",
                "message_id": inbound_message_id,
                "sender_name": "PurpleCanyon",
                "to": ["BlueLake"],
                "body_md": "This must not be recorded as a local-only remote reply.",
            },
        )
        error_text = " ".join(getattr(content, "text", "") for content in reply.content)
        async with get_session() as session:
            after_result = await session.execute(text("SELECT COUNT(*) FROM messages"))
            message_count_after = int(after_result.scalar_one())

        assert reply.isError is True
        assert error_types == ["BRIDGE_PROVENANCE_MISSING"]
        assert "refusing a local-only reply" in error_text
        assert message_count_after == message_count_before


@pytest.mark.asyncio
async def test_reply_to_bridged_message_rejects_explicit_local_relay(isolated_env, monkeypatch):
    """Explicit relay names cannot override recorded remote provenance."""
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    error_types = []

    def capture_tool_error(_tool_name, error):
        error_types.append(error.error_type)

    monkeypatch.setattr(app_module, "_record_tool_error", capture_tool_error)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/Antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/Antigravity",
                "program": "codex-cli",
                "model": "test",
                "name": "PurpleCanyon",
            },
        )
        inbound = await client.call_tool(
            "bridge_receive_message",
            {
                "project_key": "/home/Antigravity",
                "to": ["PurpleCanyon"],
                "subject": "Remote work order",
                "body_md": "Structured remote provenance is present.",
                "source_host": "Primus",
                "source_agent": "RoseStone",
                "source_project_key": "/usr/production",
                "external_message_id": "primus-bridge-1",
                "external_thread_id": "primus-thread-1",
                "bridge_dedupe_id": "primus:bridge-1:datacube",
                "topic": "cross-system",
            },
        )
        async with get_session() as session:
            result = await session.execute(
                text(
                    "SELECT a.name FROM agents AS a "
                    "JOIN messages AS m ON m.sender_id = a.id "
                    "WHERE m.id = :message_id"
                ),
                {"message_id": inbound.data["id"]},
            )
            relay_name = str(result.scalar_one())

        reply = await client.call_tool_mcp(
            "reply_message",
            {
                "project_key": "/home/Antigravity",
                "message_id": inbound.data["id"],
                "sender_name": "PurpleCanyon",
                "to": [relay_name],
                "body_md": "Do not bypass the remote bridge queue.",
            },
        )
        error_text = " ".join(getattr(content, "text", "") for content in reply.content)

        assert reply.isError is True
        assert error_types == ["BRIDGE_LOCAL_RELAY_REPLY_FORBIDDEN"]
        assert "refusing an explicit local relay recipient" in error_text


@pytest.mark.asyncio
async def test_reply_to_bridged_message_rejects_all_recipient_overrides(isolated_env, monkeypatch):
    """A bridged reply has one safe destination: its recorded remote sender."""
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    monkeypatch.setenv(
        "AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS", _test_bridge_peer_token("Primus")
    )
    error_types = []

    async def fake_call_bridge_peer_tool(**_kwargs):
        return {"id": 4243}

    def capture_tool_error(_tool_name, error):
        error_types.append(error.error_type)

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", fake_call_bridge_peer_tool)
    monkeypatch.setattr(app_module, "_record_tool_error", capture_tool_error)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/Antigravity"})
        for name in ("PurpleCanyon", "LocalObserver"):
            await client.call_tool(
                "register_agent",
                {
                    "project_key": "/home/Antigravity",
                    "program": "codex-cli",
                    "model": "test",
                    "name": name,
                },
            )
        for host_key in ("Primus",):
            await client.call_tool(
                "upsert_bridge_peer",
                {
                    "host_key": host_key,
                    "api_url": f"http://127.0.0.1:187{len(host_key)}/api/",
                    "project_key": "/remote-origin-project",
                    "auth_token": _test_bridge_peer_token(host_key),
                    "bridge_protocol_version": 1,
                },
            )
        inbound = await client.call_tool(
            "bridge_receive_message",
            {
                "project_key": "/home/Antigravity",
                "to": ["PurpleCanyon"],
                "subject": "Remote work order",
                "body_md": "Structured remote provenance is present.",
                "source_host": "Primus",
                "source_agent": "RoseStone",
                "source_project_key": "/remote-origin-project",
                "external_message_id": "primus-bridge-override",
                "external_thread_id": "primus-thread-override",
                "bridge_dedupe_id": "primus:bridge-override:datacube",
                "topic": "cross-system",
            },
        )
        async with get_session() as session:
            before_messages = int(
                (await session.execute(text("SELECT COUNT(*) FROM messages"))).scalar_one()
            )
            before_deliveries = int(
                (await session.execute(text("SELECT COUNT(*) FROM agent_mail_bridge_deliveries"))).scalar_one()
            )

        unsafe_overrides = (
            {"to": ["LocalObserver"]},
            {"to": ["OtherAgent@OtherHost"]},
            {"to": ["RoseStone@Primus"], "cc": ["LocalObserver"]},
            {"to": ["RoseStone@Primus"], "bcc": ["LocalObserver"]},
        )
        for override in unsafe_overrides:
            reply = await client.call_tool_mcp(
                "reply_message",
                {
                    "project_key": "/home/Antigravity",
                    "message_id": inbound.data["id"],
                    "sender_name": "PurpleCanyon",
                    "body_md": "Do not redirect or copy this bridged reply.",
                    **override,
                },
            )
            assert reply.isError is True

        async with get_session() as session:
            after_messages = int(
                (await session.execute(text("SELECT COUNT(*) FROM messages"))).scalar_one()
            )
            after_deliveries = int(
                (await session.execute(text("SELECT COUNT(*) FROM agent_mail_bridge_deliveries"))).scalar_one()
            )

        assert error_types == ["BRIDGE_REPLY_RECIPIENT_OVERRIDE_FORBIDDEN"] * len(unsafe_overrides)
        assert after_messages == before_messages
        assert after_deliveries == before_deliveries

        accepted = await client.call_tool(
            "reply_message",
            {
                "project_key": "/home/Antigravity",
                "message_id": inbound.data["id"],
                "sender_name": "PurpleCanyon",
                "to": ["RoseStone@Primus"],
                "body_md": "This explicitly retains the recorded remote recipient.",
            },
        )
        assert accepted.data["remote_delivery_state"] == "queued_remote"
        bridge = accepted.data["bridge_deliveries"][0]
        assert bridge["dest_host"] == "Primus"
        assert bridge["dest_agent"] == "RoseStone"


@pytest.mark.asyncio
async def test_bridge_receive_preserves_remote_provenance(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Primus")
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        await client.call_tool(
            "upsert_bridge_peer",
            {
                "host_key": "Datacube",
                "auth_token": "secret",
                "bridge_protocol_version": 1,
            },
        )
        registration = await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": "RoseStone",
            },
        )
        token = registration.data["registration_token"]

        received = await client.call_tool(
            "bridge_receive_message",
            {
                "project_key": "/home/antigravity",
                "to": ["RoseStone"],
                "subject": "Inbound",
                "body_md": "from datacube",
                "source_host": "Datacube",
                "source_agent": "PurpleCanyon",
                "peer_token": "secret",
                "source_project_key": "/home/Antigravity",
                "external_message_id": "11192",
                "external_thread_id": "thread-1",
                "bridge_dedupe_id": "datacube:11192:swiftcat",
                "topic": "cross-system",
            },
        )

        assert received.data["from"] == "PurpleCanyon@Datacube"
        assert received.data["external_sender"]["host"] == "Datacube"
        assert received.data["external_sender"]["name"] == "PurpleCanyon"
        assert received.data["external_sender"]["project_key"] == "/home/Antigravity"
        assert received.data["attestation"]["status"] == "legacy_unattested"
        assert received.data["attestation"]["version"] == 0

        inbox = await client.call_tool(
            "fetch_inbox",
            {
                "project_key": "/home/antigravity",
                "agent_name": "RoseStone",
                "registration_token": token,
                "include_bodies": True,
                "topic": "cross-system",
            },
        )
        inbox_items = _tool_list(inbox)
        assert inbox_items[0]["from"] == "RoseStone"
        assert inbox_items[0]["external_sender"]["name"] == "PurpleCanyon"
        assert inbox_items[0]["external_sender"]["host"] == "Datacube"

        duplicate = await client.call_tool(
            "bridge_receive_message",
            {
                "project_key": "/home/antigravity",
                "to": ["RoseStone"],
                "subject": "Inbound",
                "body_md": "from datacube",
                "source_host": "Datacube",
                "source_agent": "PurpleCanyon",
                "peer_token": "secret",
                "source_project_key": "/home/Antigravity",
                "external_message_id": "11192",
                "bridge_dedupe_id": "datacube:11192:swiftcat",
            },
        )
        assert duplicate.data["duplicate"] is True
        assert duplicate.data["id"] == received.data["id"]


@pytest.mark.asyncio
async def test_bridge_receive_attested_digest_is_verified_and_idempotent(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Primus")
    error_types = []

    def capture_tool_error(_tool_name, error):
        error_types.append(error.error_type)

    monkeypatch.setattr(app_module, "_record_tool_error", capture_tool_error)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        await client.call_tool(
            "upsert_bridge_peer",
            {"host_key": "Datacube", "auth_token": "secret", "bridge_protocol_version": 1},
        )
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": "RoseStone",
            },
        )
        body = "exact UTF-8 body: cafe\u0301"
        digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
        args = {
            "project_key": "/home/antigravity",
            "to": ["RoseStone"],
            "subject": "Attested inbound",
            "body_md": body,
            "source_host": "Datacube",
            "source_agent": "PurpleCanyon",
            "peer_token": "secret",
            "source_project_key": "/home/Antigravity",
            "external_message_id": "attested-100",
            "bridge_dedupe_id": "datacube:attested-100:swiftcat",
            "body_sha256": digest,
            "attestation_version": 1,
            "message_revision": 1,
        }
        received = await client.call_tool("bridge_receive_message", args)
        assert received.data["attestation"] == {
            "status": "attested",
            "version": 1,
            "body_sha256": digest,
            "revision": 1,
            "supersedes_message_id": None,
        }

        duplicate = await client.call_tool("bridge_receive_message", args)
        assert duplicate.data["duplicate"] is True
        assert duplicate.data["id"] == received.data["id"]

        revision_body = "attested revision two"
        non_monotonic = await client.call_tool_mcp(
            "bridge_receive_message",
            {
                **args,
                "external_message_id": "attested-101",
                "bridge_dedupe_id": "datacube:attested-101:swiftcat",
                "body_md": revision_body,
                "body_sha256": hashlib.sha256(revision_body.encode("utf-8")).hexdigest(),
                "message_revision": 1,
                "supersedes_message_id": "attested-100",
            },
        )
        non_monotonic_error = " ".join(getattr(content, "text", "") for content in non_monotonic.content)
        assert non_monotonic.isError is True
        assert "must be greater than the superseded message revision" in non_monotonic_error

        revised = await client.call_tool(
            "bridge_receive_message",
            {
                **args,
                "external_message_id": "attested-101",
                "bridge_dedupe_id": "datacube:attested-101:swiftcat",
                "body_md": revision_body,
                "body_sha256": hashlib.sha256(revision_body.encode("utf-8")).hexdigest(),
                "message_revision": 2,
                "supersedes_message_id": "attested-100",
            },
        )
        assert revised.data["attestation"]["revision"] == 2
        assert revised.data["attestation"]["supersedes_message_id"] == "attested-100"

        same_revision = await client.call_tool(
            "bridge_receive_message",
            {
                **args,
                "external_message_id": "attested-102",
                "bridge_dedupe_id": "datacube:attested-102:swiftcat",
                "body_md": revision_body,
                "body_sha256": hashlib.sha256(revision_body.encode("utf-8")).hexdigest(),
                "message_revision": 2,
                "supersedes_message_id": "attested-100",
            },
        )
        assert same_revision.data["duplicate"] is True
        assert same_revision.data["id"] == revised.data["id"]

        conflicting_revision_body = "conflicting revision two"
        conflicting_revision = await client.call_tool_mcp(
            "bridge_receive_message",
            {
                **args,
                "external_message_id": "attested-103",
                "bridge_dedupe_id": "datacube:attested-103:swiftcat",
                "body_md": conflicting_revision_body,
                "body_sha256": hashlib.sha256(conflicting_revision_body.encode("utf-8")).hexdigest(),
                "message_revision": 2,
                "supersedes_message_id": "attested-100",
            },
        )
        conflicting_error = " ".join(getattr(content, "text", "") for content in conflicting_revision.content)
        assert conflicting_revision.isError is True
        assert "different message at this revision" in conflicting_error

        late_revision_body = "arrives before its parent"
        late_revision = await client.call_tool(
            "bridge_receive_message",
            {
                **args,
                "external_message_id": "late-revision",
                "bridge_dedupe_id": "datacube:late-revision:swiftcat",
                "body_md": late_revision_body,
                "body_sha256": hashlib.sha256(late_revision_body.encode("utf-8")).hexdigest(),
                "message_revision": 2,
                "supersedes_message_id": "late-root",
            },
        )
        late_parent_body = "parent arrives later"
        late_parent = await client.call_tool(
            "bridge_receive_message",
            {
                **args,
                "external_message_id": "late-root",
                "bridge_dedupe_id": "datacube:late-root:swiftcat",
                "body_md": late_parent_body,
                "body_sha256": hashlib.sha256(late_parent_body.encode("utf-8")).hexdigest(),
                "message_revision": 1,
                "supersedes_message_id": None,
            },
        )
        assert late_revision.data["attestation"]["revision"] == 2
        assert late_parent.data["attestation"]["revision"] == 1

        changed_body = "same key, different body"
        changed = await client.call_tool_mcp(
            "bridge_receive_message",
            {
                **args,
                "body_md": changed_body,
                "body_sha256": hashlib.sha256(changed_body.encode("utf-8")).hexdigest(),
            },
        )
        changed_error = " ".join(getattr(content, "text", "") for content in changed.content)
        assert changed.isError is True
        assert "different body attestation or revision data" in changed_error

        bad_digest = await client.call_tool_mcp(
            "bridge_receive_message",
            {
                **args,
                "bridge_dedupe_id": "datacube:bad-digest:swiftcat",
                "body_sha256": "0" * 64,
            },
        )
        bad_error = " ".join(getattr(content, "text", "") for content in bad_digest.content)
        assert bad_digest.isError is True
        assert "does not match the exact UTF-8 body_md payload" in bad_error
        assert error_types == [
            "NON_MONOTONIC_MESSAGE_REVISION",
            "CONFLICTING_MESSAGE_REVISION",
            "BRIDGE_DEDUPE_ATTESTATION_MISMATCH",
            "BODY_DIGEST_MISMATCH",
        ]


@pytest.mark.asyncio
async def test_schema_migrates_existing_sqlite_bridge_and_message_tables(isolated_env, tmp_path):
    db_path = tmp_path / "test.sqlite3"
    connection = sqlite3.connect(db_path)
    try:
        connection.executescript(
            """
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY,
                project_id INTEGER NOT NULL,
                sender_id INTEGER NOT NULL,
                thread_id VARCHAR(128),
                subject VARCHAR(512) NOT NULL,
                body_md TEXT NOT NULL,
                importance VARCHAR(16) NOT NULL DEFAULT 'normal',
                ack_required BOOLEAN NOT NULL DEFAULT 0,
                created_ts DATETIME NOT NULL,
                attachments JSON NOT NULL DEFAULT '[]'
            );
            CREATE TABLE agent_mail_bridge_deliveries (
                id INTEGER PRIMARY KEY,
                bridge_id VARCHAR(128) NOT NULL,
                local_message_id INTEGER,
                source_host VARCHAR(64) NOT NULL,
                source_agent VARCHAR(128) NOT NULL,
                source_project_key VARCHAR(255) NOT NULL DEFAULT '',
                dest_host VARCHAR(64) NOT NULL,
                dest_agent VARCHAR(128) NOT NULL,
                dest_project_key VARCHAR(255) NOT NULL DEFAULT '',
                remote_message_id VARCHAR(128),
                status VARCHAR(32) NOT NULL DEFAULT 'queued',
                attempts INTEGER NOT NULL DEFAULT 0,
                last_error VARCHAR(2048) NOT NULL DEFAULT '',
                created_ts DATETIME NOT NULL,
                updated_ts DATETIME NOT NULL,
                delivered_ts DATETIME,
                read_ts DATETIME,
                ack_ts DATETIME,
                completed_ts DATETIME
            );
            """
        )
        connection.commit()
    finally:
        connection.close()

    await ensure_schema()
    async with get_session() as session:
        message_columns = {row[1] for row in (await session.execute(text("PRAGMA table_info(messages)"))).all()}
        delivery_columns = {
            row[1] for row in (await session.execute(text("PRAGMA table_info(agent_mail_bridge_deliveries)"))).all()
        }
        peer_columns = {row[1] for row in (await session.execute(text("PRAGMA table_info(agent_mail_peers)"))).all()}
        triggers = {
            row[0]
            for row in (
                await session.execute(
                    text(
                        "SELECT name FROM sqlite_master "
                        "WHERE type = 'trigger' "
                        "AND name IN ('messages_legacy_attestation_immutable', 'messages_attested_immutable')"
                    )
                )
            ).all()
        }
    assert {
        "body_sha256",
        "attestation_version",
        "revision",
        "supersedes_message_id",
        "bridge_dedupe_scope",
        "bridge_revision_scope",
    }.issubset(message_columns)
    assert {"body_sha256", "attestation_version", "message_revision", "supersedes_message_id"}.issubset(
        delivery_columns
    )
    assert "bridge_protocol_version" in peer_columns
    assert triggers == {"messages_legacy_attestation_immutable", "messages_attested_immutable"}


@pytest.mark.asyncio
async def test_bridge_revision_lineage_is_scoped_to_project_and_remote_provenance(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Primus")
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool(
            "upsert_bridge_peer",
            {"host_key": "Datacube", "auth_token": "secret", "bridge_protocol_version": 1},
        )
        for project_key in ("/home/alpha", "/home/beta"):
            await client.call_tool("ensure_project", {"human_key": project_key})
            await client.call_tool(
                "register_agent",
                {
                    "project_key": project_key,
                    "program": "codex",
                    "model": "gpt-5",
                    "name": "RoseStone",
                },
            )

        first_body = "first project revision one"
        await client.call_tool(
            "bridge_receive_message",
            {
                "project_key": "/home/alpha",
                "to": ["RoseStone"],
                "subject": "Alpha history",
                "body_md": first_body,
                "source_host": "Datacube",
                "source_agent": "PurpleCanyon",
                "peer_token": "secret",
                "source_project_key": "/remote/alpha",
                "external_message_id": "shared-12655",
                "bridge_dedupe_id": "datacube:alpha:shared-12655",
                "body_sha256": hashlib.sha256(first_body.encode("utf-8")).hexdigest(),
                "attestation_version": 1,
                "message_revision": 1,
            },
        )

        beta_body = "beta legacy correction"
        beta = await client.call_tool(
            "bridge_receive_message",
            {
                "project_key": "/home/beta",
                "to": ["RoseStone"],
                "subject": "Beta correction",
                "body_md": beta_body,
                "source_host": "Datacube",
                "source_agent": "PurpleCanyon",
                "peer_token": "secret",
                "source_project_key": "/remote/beta",
                "external_message_id": "shared-12660",
                "bridge_dedupe_id": "datacube:beta:shared-12660",
                "body_sha256": hashlib.sha256(beta_body.encode("utf-8")).hexdigest(),
                "attestation_version": 1,
                "message_revision": 1,
                "supersedes_message_id": "shared-12655",
            },
        )

        assert beta.data["attestation"]["revision"] == 1
        assert beta.data["attestation"]["supersedes_message_id"] == "shared-12655"
        assert beta.data["external_sender"] == {
            "host": "Datacube",
            "name": "PurpleCanyon",
            "message_id": "shared-12660",
            "project_key": "/remote/beta",
            "thread_id": None,
            "bridge_dedupe_id": "datacube:beta:shared-12660",
        }


@pytest.mark.asyncio
async def test_bridge_dedupe_scope_prevents_cross_project_remote_collision(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Primus")
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool(
            "upsert_bridge_peer",
            {"host_key": "Datacube", "auth_token": "secret", "bridge_protocol_version": 1},
        )
        for project_key in ("/home/alpha", "/home/beta"):
            await client.call_tool("ensure_project", {"human_key": project_key})
            await client.call_tool(
                "register_agent",
                {
                    "project_key": project_key,
                    "program": "codex",
                    "model": "gpt-5",
                    "name": "RoseStone",
                },
            )

        alpha_body = "alpha attested root"
        await client.call_tool(
            "bridge_receive_message",
            {
                "project_key": "/home/alpha",
                "to": ["RoseStone"],
                "subject": "Alpha root",
                "body_md": alpha_body,
                "source_host": "Datacube",
                "source_agent": "PurpleCanyon",
                "peer_token": "secret",
                "source_project_key": "/remote/alpha",
                "external_message_id": "shared-12655",
                "bridge_dedupe_id": "datacube:collision",
                "body_sha256": hashlib.sha256(alpha_body.encode("utf-8")).hexdigest(),
                "attestation_version": 1,
                "message_revision": 1,
            },
        )

        beta_body = "beta attested correction"
        beta = await client.call_tool(
            "bridge_receive_message",
            {
                "project_key": "/home/beta",
                "to": ["RoseStone"],
                "subject": "Beta correction",
                "body_md": beta_body,
                "source_host": "Datacube",
                "source_agent": "PurpleCanyon",
                "peer_token": "secret",
                "source_project_key": "/remote/beta",
                "external_message_id": "shared-12660",
                "bridge_dedupe_id": "datacube:collision",
                "body_sha256": hashlib.sha256(beta_body.encode("utf-8")).hexdigest(),
                "attestation_version": 1,
                "message_revision": 1,
                "supersedes_message_id": "shared-12655",
            },
        )

        assert beta.data["attestation"]["revision"] == 1
        assert beta.data["external_sender"]["project_key"] == "/remote/beta"
        assert beta.data["external_sender"]["message_id"] == "shared-12660"


@pytest.mark.asyncio
async def test_bridge_receive_concurrent_idempotent_retry_rereads_scoped_duplicate(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Primus")
    server = build_mcp_server()
    original_create_message = app_module._create_message
    injected_race = False

    async def create_then_simulate_unique_race(*args, **kwargs):
        nonlocal injected_race
        if not injected_race:
            injected_race = True
            await original_create_message(*args, **kwargs)
            raise IntegrityError("INSERT", {}, Exception("UNIQUE constraint failed: messages.bridge_dedupe_id"))
        return await original_create_message(*args, **kwargs)

    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        await client.call_tool(
            "upsert_bridge_peer",
            {"host_key": "Datacube", "auth_token": "secret", "bridge_protocol_version": 1},
        )
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": "RoseStone",
            },
        )
        monkeypatch.setattr(app_module, "_create_message", create_then_simulate_unique_race)
        body = "race-safe attested inbound"
        raced = await client.call_tool(
            "bridge_receive_message",
            {
                "project_key": "/home/antigravity",
                "to": ["RoseStone"],
                "subject": "Concurrent retry",
                "body_md": body,
                "source_host": "Datacube",
                "source_agent": "PurpleCanyon",
                "peer_token": "secret",
                "source_project_key": "/remote/antigravity",
                "external_message_id": "race-12665",
                "bridge_dedupe_id": "datacube:race-12665",
                "body_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
                "attestation_version": 1,
                "message_revision": 1,
            },
        )

    assert raced.data["duplicate"] is True
    assert injected_race is True


@pytest.mark.asyncio
async def test_bridge_receive_rejects_legacy_or_ambiguous_delivery(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Primus")
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        await client.call_tool(
            "upsert_bridge_peer",
            {"host_key": "Datacube", "auth_token": "secret", "bridge_protocol_version": 1},
        )
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "codex",
                "model": "local",
                "name": "RoseStone",
            },
        )
        rejected = await client.call_tool_mcp(
            "bridge_receive_message",
            {
                "project_key": "/home/antigravity",
                "to": ["RoseStone"],
                "subject": "Legacy 12655",
                "body_md": "legacy body",
                "source_host": "Datacube",
                "source_agent": "PurpleCanyon",
                "peer_token": "secret",
                "external_message_id": "12655",
                "bridge_dedupe_id": "datacube:12655",
            },
        )
        error_text = " ".join(getattr(content, "text", "") for content in rejected.content)
        assert rejected.isError is True
        assert "source_project_key is required" in error_text


@pytest.mark.asyncio
async def test_bridge_flush_refuses_source_body_mutated_after_queue(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    monkeypatch.setenv("AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS", "secret")
    bridge_calls = []

    async def fake_call_bridge_peer_tool(**kwargs):
        bridge_calls.append(kwargs)
        return {"id": 99}

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", fake_call_bridge_peer_tool)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/Antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/Antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": "PurpleCanyon",
            },
        )
        await client.call_tool(
            "upsert_bridge_peer",
            {
                "host_key": "Primus",
                "api_url": "http://127.0.0.1:18766/api/",
                "project_key": "/home/antigravity",
                "auth_token": "secret",
                "bridge_protocol_version": 1,
            },
        )
        sent = await client.call_tool(
            "send_message",
            {
                "project_key": "/home/Antigravity",
                "sender_name": "PurpleCanyon",
                "to": ["RoseStone@Primus"],
                "subject": "Queued body mutation",
                "body_md": "original queued body",
            },
        )
        delivery = sent.data["bridge_deliveries"][0]
        async with get_session() as session:
            # Simulate a pre-trigger or out-of-band modification. Production
            # attested rows are protected by the trigger tested above.
            await session.execute(text("DROP TRIGGER messages_attested_immutable"))
            await session.execute(
                text("UPDATE messages SET body_md = 'mutated after queue' WHERE id = :id"),
                {"id": delivery["local_message_id"]},
            )
            await session.commit()

        flushed = await client.call_tool("flush_bridge_deliveries", {"limit": 5})
        assert flushed.data["failed"] == 1
        assert bridge_calls == []
        listed = await client.call_tool("list_bridge_deliveries", {"status": "failed"})
        failed = _tool_list(listed)[0]
        assert failed["bridge_id"] == delivery["bridge_id"]
        assert failed["last_error"] == "source message attestation no longer matches the queued bridge snapshot"


@pytest.mark.asyncio
async def test_bridge_flush_blocks_attested_delivery_for_legacy_peer(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    monkeypatch.setenv("AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS", "secret")
    bridge_calls = []

    async def fake_call_bridge_peer_tool(**kwargs):
        bridge_calls.append(kwargs)
        return {"id": 99}

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", fake_call_bridge_peer_tool)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/Antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/Antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": "PurpleCanyon",
            },
        )
        # The default protocol version is deliberately legacy/unknown.
        await client.call_tool(
            "upsert_bridge_peer",
            {
                "host_key": "Primus",
                "api_url": "http://127.0.0.1:18766/api/",
                "project_key": "/home/antigravity",
                "auth_token": "secret",
            },
        )
        await client.call_tool(
            "send_message",
            {
                "project_key": "/home/Antigravity",
                "sender_name": "PurpleCanyon",
                "to": ["RoseStone@Primus"],
                "subject": "Attested must not downgrade",
                "body_md": "attested body",
            },
        )

        flushed = await client.call_tool("flush_bridge_deliveries", {"limit": 5})

    assert flushed.data["blocked"] == 1
    assert bridge_calls == []
    assert flushed.data["results"][0]["last_error"] == "bridge peer does not support body attestation"


@pytest.mark.asyncio
async def test_flush_blocks_stale_queued_identity_without_network_delivery(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    bridge_calls = []

    async def fake_call_bridge_peer_tool(**kwargs):
        bridge_calls.append(kwargs)
        return {"id": 99}

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", fake_call_bridge_peer_tool)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/Antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/Antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": "PurpleCanyon",
            },
        )
        await client.call_tool(
            "upsert_bridge_peer",
            {
                "host_key": "Primus",
                "api_url": "http://127.0.0.1:18766/api/",
                "project_key": "/home/antigravity",
                "auth_token": "secret",
                "bridge_protocol_version": 1,
            },
        )
        local = await client.call_tool(
            "send_message",
            {
                "project_key": "/home/Antigravity",
                "sender_name": "PurpleCanyon",
                "to": ["PurpleCanyon"],
                "subject": "Stale queued source",
                "body_md": "local body",
            },
        )
        async with get_session() as session:
            session.add(
                AgentMailBridgeDelivery(
                    bridge_id="stale-identity-bridge",
                    local_message_id=local.data["deliveries"][0]["payload"]["id"],
                    source_host="Datacube",
                    source_agent="TealCove",
                    source_project_key="/home/Antigravity",
                    dest_host="Primus",
                    dest_agent="RoseStone",
                    dest_project_key="/home/antigravity",
                    status="queued",
                )
            )
            await session.commit()

        flushed = await client.call_tool("flush_bridge_deliveries", {"limit": 5})

    assert flushed.data["blocked"] == 1
    assert bridge_calls == []
    assert "BRIDGE_RETIRED_IDENTITY" in flushed.data["results"][0]["last_error"]


@pytest.mark.asyncio
async def test_bridge_rejects_remote_export_of_cross_origin_supersession(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    monkeypatch.setenv("AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS", "secret")
    bridge_calls = []

    async def fake_call_bridge_peer_tool(**kwargs):
        bridge_calls.append(kwargs)
        return {"id": 99}

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", fake_call_bridge_peer_tool)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/Antigravity"})
        for name in ("PurpleCanyon",):
            await client.call_tool(
                "register_agent",
                {
                    "project_key": "/home/Antigravity",
                    "program": "codex",
                    "model": "gpt-5",
                    "name": name,
                },
            )
        await client.call_tool(
            "upsert_bridge_peer",
            {
                "host_key": "Primus",
                "api_url": "http://127.0.0.1:18766/api/",
                "project_key": "/home/primus",
                "auth_token": "secret",
                "bridge_protocol_version": 1,
            },
        )
        inbound_body = "remote attested root"
        inbound = await client.call_tool(
            "bridge_receive_message",
            {
                "project_key": "/home/Antigravity",
                "to": ["PurpleCanyon"],
                "subject": "Remote root",
                "body_md": inbound_body,
                "source_host": "Primus",
                "source_agent": "RoseStone",
                "peer_token": "secret",
                "source_project_key": "/home/primus",
                "external_message_id": "primus-12655",
                "bridge_dedupe_id": "primus:12655",
                "body_sha256": hashlib.sha256(inbound_body.encode("utf-8")).hexdigest(),
                "attestation_version": 1,
                "message_revision": 1,
            },
        )
        rejected = await client.call_tool_mcp(
            "send_message",
            {
                "project_key": "/home/Antigravity",
                "sender_name": "PurpleCanyon",
                "to": ["RoseStone@Primus"],
                "subject": "Local correction",
                "body_md": "local correction body",
                "supersedes_message_id": inbound.data["id"],
            },
        )

    error_text = " ".join(getattr(content, "text", "") for content in rejected.content)
    assert rejected.isError is True
    assert "cannot be bridged" in error_text
    assert bridge_calls == []
    async with get_session() as session:
        stored_supersedes = (
            await session.execute(
                text("SELECT supersedes_message_id FROM messages WHERE subject = 'Local correction'")
            )
        ).scalar_one()
    assert stored_supersedes == str(inbound.data["id"])


@pytest.mark.asyncio
async def test_bridge_receive_rejects_unconfigured_peer_before_any_write(isolated_env, monkeypatch):
    """A claimed host cannot create a remote identity or a local message by itself."""
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    server = build_mcp_server()
    async with FastMCPClient(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "workx",
                "model": "local",
                "name": "PurpleCanyon",
            },
        )
        async with get_session() as session:
            messages_before = int((await session.execute(text("SELECT COUNT(*) FROM messages"))).scalar_one())
            remote_before = int(
                (await session.execute(text("SELECT COUNT(*) FROM agent_mail_remote_identities"))).scalar_one()
            )

        rejected = await client.call_tool_mcp(
            "bridge_receive_message",
            {
                "project_key": "/home/antigravity",
                "to": ["PurpleCanyon"],
                "subject": "Untrusted inbound",
                "body_md": "must not write",
                "source_host": "Primus",
                "source_agent": "RoseStone",
                "source_project_key": "/usr/production",
            },
        )
        error_text = " ".join(getattr(content, "text", "") for content in rejected.content)

        async with get_session() as session:
            messages_after = int((await session.execute(text("SELECT COUNT(*) FROM messages"))).scalar_one())
            remote_after = int(
                (await session.execute(text("SELECT COUNT(*) FROM agent_mail_remote_identities"))).scalar_one()
            )

    assert rejected.isError is True
    assert "not configured" in error_text
    assert messages_after == messages_before
    assert remote_after == remote_before


@pytest.mark.asyncio
async def test_bridge_receive_reuses_existing_recipient_without_identity_mutation(isolated_env, monkeypatch):
    """The one-recipient fallback must not manufacture or overwrite a relay persona."""
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        registration = await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "workx",
                "model": "local-27b",
                "name": "PurpleCanyon",
                "task_description": "interactive runner",
            },
        )
        received = await client.call_tool(
            "bridge_receive_message",
            {
                "project_key": "/home/antigravity",
                "to": ["PurpleCanyon"],
                "subject": "Trusted inbound",
                "body_md": "preserve the recipient profile",
                "source_host": "Primus",
                "source_agent": "RoseStone",
                "source_project_key": "/usr/production",
            },
        )
        async with get_session() as session:
            profile = (
                await session.execute(
                    text("SELECT name, program, model, task_description FROM agents WHERE id = :id"),
                    {"id": registration.data["id"]},
                )
            ).one()
            agent_count = int((await session.execute(text("SELECT COUNT(*) FROM agents"))).scalar_one())

    assert received.data["from"] == "RoseStone@Primus"
    assert tuple(profile) == ("PurpleCanyon", "workx", "local-27b", "interactive runner")
    assert agent_count == 1


@pytest.mark.asyncio
async def test_bridge_receive_rejects_noncanonical_bridge_agent_without_creation(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    server = build_mcp_server()
    await _ensure_trusted_bridge_test_peer("Primus")
    async with FastMCPClient(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "workx",
                "model": "local",
                "name": "PurpleCanyon",
            },
        )
        rejected = await client.call_tool_mcp(
            "bridge_receive_message",
            {
                "project_key": "/home/antigravity",
                "to": ["PurpleCanyon"],
                "subject": "No relay creation",
                "body_md": "must remain fail-closed",
                "source_host": "Primus",
                "source_agent": "RoseStone",
                "source_project_key": "/usr/production",
                "peer_token": _test_bridge_peer_token("Primus"),
                "bridge_agent_name": "DriftRelay",
            },
        )
        error_text = " ".join(getattr(content, "text", "") for content in rejected.content)
        async with get_session() as session:
            names = [row[0] for row in (await session.execute(text("SELECT name FROM agents ORDER BY name"))).all()]
            remote_count = int(
                (await session.execute(text("SELECT COUNT(*) FROM agent_mail_remote_identities"))).scalar_one()
            )

    assert rejected.isError is True
    assert "must be the existing local owner 'PurpleCanyon'" in error_text
    assert names == ["PurpleCanyon"]
    assert remote_count == 0


@pytest.mark.asyncio
async def test_bridge_receive_peer_token_enforced_when_configured(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Primus")
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": "RoseStone",
            },
        )
        await client.call_tool(
            "upsert_bridge_peer",
            {
                "host_key": "Datacube",
                "display_name": "Datacube",
                "auth_token": "secret",
                "bridge_protocol_version": 1,
            },
        )

        missing = await client.call_tool_mcp(
            "bridge_receive_message",
            {
                "project_key": "/home/antigravity",
                "to": ["RoseStone"],
                "subject": "Inbound",
                "body_md": "from datacube",
                "source_host": "Datacube",
                "source_agent": "PurpleCanyon",
                "source_project_key": "/home/Antigravity",
            },
        )
        assert missing.isError is True
        assert "missing peer_token" in " ".join(getattr(content, "text", "") for content in missing.content)

        with pytest.raises(ToolError):
            await client.call_tool(
                "bridge_receive_message",
                {
                    "project_key": "/home/antigravity",
                    "to": ["RoseStone"],
                    "subject": "Inbound",
                    "body_md": "from datacube",
                    "source_host": "Datacube",
                    "source_agent": "PurpleCanyon",
                    "source_project_key": "/home/Antigravity",
                    "peer_token": "wrong",
                },
            )

        ok = await client.call_tool(
            "bridge_receive_message",
            {
                "project_key": "/home/antigravity",
                "to": ["RoseStone"],
                "subject": "Inbound",
                "body_md": "from datacube",
                "source_host": "Datacube",
                "source_agent": "PurpleCanyon",
                "source_project_key": "/home/Antigravity",
                "peer_token": "secret",
            },
        )
        assert ok.data["from"] == "PurpleCanyon@Datacube"


@pytest.mark.asyncio
async def test_bridge_receive_fails_closed_when_peer_token_hash_is_blank(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Primus")
    await ensure_schema()
    async with get_session() as session:
        session.add(
            AgentMailPeer(
                host_key="Datacube",
                display_name="Datacube",
                auth_token_hash="",
                enabled=True,
                bridge_protocol_version=1,
            )
        )
        await session.commit()

    server = build_mcp_server()
    async with FastMCPClient(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "workx",
                "model": "local-27b",
                "name": "RoseStone",
            },
        )
        async with get_session() as session:
            before = int((await session.execute(select(func.count()).select_from(Message))).scalar_one())
        rejected = await client.call_tool_mcp(
            "bridge_receive_message",
            {
                "project_key": "/home/antigravity",
                "to": ["RoseStone"],
                "subject": "Reject blank peer credential",
                "body_md": "a peer with an empty token hash is untrusted",
                "source_host": "Datacube",
                "source_agent": "PurpleCanyon",
                "source_project_key": "/home/Antigravity",
                "peer_token": _test_bridge_peer_token("Datacube"),
            },
        )
        error_text = " ".join(getattr(content, "text", "") for content in rejected.content)
        async with get_session() as session:
            after = int((await session.execute(select(func.count()).select_from(Message))).scalar_one())

    assert rejected.isError is True
    assert "no configured peer token" in error_text
    assert after == before == 0


@pytest.mark.asyncio
async def test_flush_bridge_delivery_retries_unreachable_peer_and_recovers_live(
    isolated_env, monkeypatch
):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    monkeypatch.setenv("AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS", "secret")
    with socket.socket() as reserved_socket:
        reserved_socket.bind(("127.0.0.1", 0))
        peer_port = reserved_socket.getsockname()[1]
    api_url = f"http://127.0.0.1:{peer_port}/api/"
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/Antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/Antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": "PurpleCanyon",
            },
        )
        await client.call_tool(
            "upsert_bridge_peer",
            {
                "host_key": "Primus",
                "api_url": api_url,
                "project_key": "/home/antigravity",
                "auth_token": "secret",
                "bridge_protocol_version": 1,
            },
        )
        sent = await client.call_tool(
            "send_message",
            {
                "project_key": "/home/Antigravity",
                "sender_name": "PurpleCanyon",
                "to": ["RoseStone@Primus"],
                "subject": "Bridge flush",
                "body_md": "deliver body",
                "thread_id": "bridge-flush",
                "topic": "cross-system",
                "ack_required": True,
            },
        )
        bridge_id = sent.data["bridge_deliveries"][0]["bridge_id"]
        local_message_id = sent.data["bridge_deliveries"][0]["local_message_id"]
        snapshot = sent.data["bridge_deliveries"][0]["attestation"]

        unreachable = await client.call_tool(
            "flush_bridge_deliveries", {"limit": 5, "timeout_s": 1}
        )
        assert unreachable.data["processed"] == 1
        assert unreachable.data["retry"] == 1
        retries = _tool_list(
            await client.call_tool("list_bridge_deliveries", {"status": "retry"})
        )
        assert len(retries) == 1
        assert retries[0]["attempts"] == 1
        assert retries[0]["last_error"]

        requests = []
        accepted_dedupe_ids = set()

        async def peer_handler(reader, writer):
            try:
                raw_headers = await reader.readuntil(b"\r\n\r\n")
                header_lines = raw_headers.decode("latin-1").split("\r\n")
                content_length = next(
                    int(line.partition(":")[2].strip())
                    for line in header_lines
                    if line.lower().startswith("content-length:")
                )
                request = json.loads(await reader.readexactly(content_length))
                requests.append(request)
                arguments = request["params"]["arguments"]
                dedupe_id = arguments["bridge_dedupe_id"]
                if dedupe_id in accepted_dedupe_ids:
                    result = {"id": 4242, "duplicate": True}
                else:
                    accepted_dedupe_ids.add(dedupe_id)
                    result = {}
                response_id = request["id"]
                if len(requests) == 2:
                    response_id = "unrelated-request"
                response_body = json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": response_id,
                        "result": {"structuredContent": result},
                    }
                ).encode("utf-8")
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(response_body)}\r\nConnection: close\r\n\r\n".encode()
                    + response_body
                )
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        peer_server = await asyncio.start_server(peer_handler, "127.0.0.1", peer_port)
        try:
            malformed_ack = await client.call_tool(
                "flush_bridge_deliveries", {"limit": 5, "timeout_s": 1}
            )
            assert malformed_ack.data["processed"] == 1
            assert malformed_ack.data["retry"] == 1
            retries = _tool_list(
                await client.call_tool("list_bridge_deliveries", {"status": "retry"})
            )
            assert len(retries) == 1
            assert retries[0]["attempts"] == 2
            assert "message id" in retries[0]["last_error"]

            mismatched_ack = await client.call_tool(
                "flush_bridge_deliveries", {"limit": 5, "timeout_s": 1}
            )
            assert mismatched_ack.data["processed"] == 1
            assert mismatched_ack.data["retry"] == 1
            retries = _tool_list(
                await client.call_tool("list_bridge_deliveries", {"status": "retry"})
            )
            assert len(retries) == 1
            assert retries[0]["attempts"] == 3
            assert "response id" in retries[0]["last_error"]

            recovered = await client.call_tool(
                "flush_bridge_deliveries", {"limit": 5, "timeout_s": 1}
            )
        finally:
            peer_server.close()
            await peer_server.wait_closed()

        assert recovered.data["processed"] == 1
        assert recovered.data["delivered"] == 1
        assert recovered.data["results"][0]["duplicate"] is True
        assert len(requests) == 3
        assert accepted_dedupe_ids == {f"Datacube:{local_message_id}:Primus:RoseStone"}
        assert requests[0]["method"] == "tools/call"
        assert requests[0]["params"]["name"] == "bridge_receive_message"
        args = requests[0]["params"]["arguments"]
        assert args["peer_token"] == "secret"
        assert args["project_key"] == "/home/antigravity"
        assert args["to"] == ["RoseStone"]
        assert args["source_host"] == "Datacube"
        assert args["source_agent"] == "PurpleCanyon"
        assert args["bridge_id"] == bridge_id
        assert args["bridge_dedupe_id"] == f"Datacube:{local_message_id}:Primus:RoseStone"
        assert args["body_sha256"] == snapshot["body_sha256"]
        assert args["attestation_version"] == 1
        assert args["message_revision"] == 1
        assert args["supersedes_message_id"] is None

        deliveries = await client.call_tool("list_bridge_deliveries", {"status": "delivered"})
        delivered = _tool_list(deliveries)[0]
        assert delivered["remote_message_id"] == "4242"
        assert delivered["attempts"] == 4
        assert delivered["completed_ts"] is not None


@pytest.mark.asyncio
async def test_bridge_delivery_succeeds_against_independent_live_loopback_peer(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    monkeypatch.setenv("AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS", "live-test-secret")
    requests = []

    async def peer_handler(reader, writer):
        try:
            raw_headers = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5)
            header_lines = raw_headers.decode("latin-1").split("\r\n")
            content_length = next(
                int(line.partition(":")[2].strip())
                for line in header_lines
                if line.lower().startswith("content-length:")
            )
            request = json.loads(await asyncio.wait_for(reader.readexactly(content_length), timeout=5))
            requests.append(request)
            body = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": request["id"],
                    "result": {"structuredContent": {"id": 6060}},
                }
            ).encode("utf-8")
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                + body
            )
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    peer_server = await asyncio.start_server(peer_handler, "127.0.0.1", 0)
    peer_port = peer_server.sockets[0].getsockname()[1]
    server = build_mcp_server()
    try:
        async with FastMCPClient(server) as client:
            await client.call_tool("ensure_project", {"human_key": "/home/Antigravity"})
            await client.call_tool(
                "register_agent",
                {
                    "project_key": "/home/Antigravity",
                    "program": "test",
                    "model": "local-test",
                    "name": "PurpleCanyon",
                },
            )
            await client.call_tool(
                "upsert_bridge_peer",
                {
                    "host_key": "Primus",
                    "api_url": f"http://127.0.0.1:{peer_port}/api/",
                    "project_key": "/home/antigravity",
                    "auth_token": "live-test-secret",
                    "bridge_protocol_version": 1,
                },
            )
            queued = await client.call_tool(
                "send_message",
                {
                    "project_key": "/home/Antigravity",
                    "sender_name": "PurpleCanyon",
                    "to": ["RoseStone@Primus"],
                    "subject": "Independent live bridge recovery",
                    "body_md": "Loopback peer received the bridge call.",
                },
            )
            assert queued.data["bridge_deliveries"][0]["status"] == "queued"

            delivered = await client.call_tool("flush_bridge_deliveries", {"limit": 5, "timeout_s": 5})

        assert delivered.data["delivered"] == 1
        assert len(requests) == 1
        request = requests[0]
        assert request["method"] == "tools/call"
        assert request["params"]["name"] == "bridge_receive_message"
        arguments = request["params"]["arguments"]
        assert arguments["peer_token"] == "live-test-secret"
        assert arguments["to"] == ["RoseStone"]
        assert arguments["project_key"] == "/home/antigravity"
    finally:
        peer_server.close()
        await peer_server.wait_closed()


@pytest.mark.asyncio
async def test_missing_peer_token_blocks_without_consuming_attempts_then_recovers(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    monkeypatch.setenv("AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS", "secret")
    calls = []

    async def fake_call_bridge_peer_tool(**kwargs):
        calls.append(kwargs)
        return {"id": 5253}

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", fake_call_bridge_peer_tool)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/Antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/Antigravity",
                "program": "test",
                "model": "local-test",
                "name": "PurpleCanyon",
            },
        )
        await client.call_tool(
            "upsert_bridge_peer",
            {
                "host_key": "Primus",
                "api_url": "http://127.0.0.1:18766/api/",
                "project_key": "/home/antigravity",
                "auth_token": "repaired-secret",
                "bridge_protocol_version": 1,
            },
        )
        await client.call_tool(
            "send_message",
            {
                "project_key": "/home/Antigravity",
                "sender_name": "PurpleCanyon",
                "to": ["RoseStone@Primus"],
                "subject": "Retry after peer token repair",
                "body_md": "A missing transport token must not consume send attempts.",
            },
        )

        for name in app_module._bridge_peer_token_env_names("Primus"):
            monkeypatch.delenv(name, raising=False)

        blocked = await client.call_tool("flush_bridge_deliveries", {"limit": 5})
        assert blocked.data["processed"] == 1
        assert blocked.data["blocked"] == 1
        first = _tool_list(await client.call_tool("list_bridge_deliveries", {"status": "blocked"}))[0]
        assert first["attempts"] == 0
        assert first["last_error"] == "bridge peer outbound token is not configured"
        assert calls == []

        repeated = await client.call_tool("flush_bridge_deliveries", {"limit": 5})
        assert repeated.data["processed"] == 0
        unchanged = _tool_list(await client.call_tool("list_bridge_deliveries", {"status": "blocked"}))[0]
        assert unchanged["attempts"] == 0
        assert calls == []

        monkeypatch.setenv("AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS", "repaired-secret")
        recovered = await client.call_tool("flush_bridge_deliveries", {"limit": 5})
        assert recovered.data["delivered"] == 1
        delivered = _tool_list(await client.call_tool("list_bridge_deliveries", {"status": "delivered"}))[0]
        assert delivered["attempts"] == 1
        assert len(calls) == 1
        assert calls[0]["arguments"]["peer_token"] == "repaired-secret"


@pytest.mark.asyncio
async def test_concurrent_bridge_flushes_claim_a_delivery_once(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    monkeypatch.setenv("AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS", "secret")
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def delayed_call_bridge_peer_tool(**kwargs):
        nonlocal calls
        calls += 1
        entered.set()
        await release.wait()
        return {"id": 4242}

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", delayed_call_bridge_peer_tool)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/Antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/Antigravity",
                "program": "test",
                "model": "local-test",
                "name": "PurpleCanyon",
            },
        )
        await client.call_tool(
            "upsert_bridge_peer",
            {
                "host_key": "Primus",
                "api_url": "http://127.0.0.1:18766/api/",
                "project_key": "/home/primus",
                "auth_token": "secret",
                "bridge_protocol_version": 1,
            },
        )
        await client.call_tool(
            "send_message",
            {
                "project_key": "/home/Antigravity",
                "sender_name": "PurpleCanyon",
                "to": ["RoseStone@Primus"],
                "subject": "Concurrent bridge flush",
                "body_md": "One delivery must be claimed once.",
            },
        )
        first_flush = asyncio.create_task(app_module._flush_bridge_deliveries_once(limit=5))
        await asyncio.wait_for(entered.wait(), timeout=5)
        overlapping_flush = await app_module._flush_bridge_deliveries_once(limit=5)
        assert overlapping_flush["processed"] == 0
        release.set()
        completed = await first_flush
        assert completed["delivered"] == 1
        assert calls == 1


@pytest.mark.asyncio
async def test_stale_bridge_attempt_cannot_overwrite_newer_delivery(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    monkeypatch.setenv("AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS", "secret")
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def delayed_failure_then_success(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            await release.wait()
            raise OSError("late failure from superseded bridge attempt")
        return {"id": 5252}

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", delayed_failure_then_success)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/Antigravity"})
        await client.call_tool(
            "register_agent",
            {"project_key": "/home/Antigravity", "program": "test", "model": "local-test", "name": "PurpleCanyon"},
        )
        await client.call_tool(
            "upsert_bridge_peer",
            {
                "host_key": "Primus",
                "api_url": "http://127.0.0.1:18766/api/",
                "project_key": "/home/antigravity",
                "auth_token": "secret",
                "bridge_protocol_version": 1,
            },
        )
        await client.call_tool(
            "send_message",
            {
                "project_key": "/home/Antigravity",
                "sender_name": "PurpleCanyon",
                "to": ["RoseStone@Primus"],
                "subject": "Stale bridge claim",
                "body_md": "A late failure must not revert a newer successful send.",
            },
        )
        first_flush = asyncio.create_task(app_module._flush_bridge_deliveries_once(limit=5))
        await asyncio.wait_for(entered.wait(), timeout=5)

        async with get_session() as session:
            row = (await session.execute(select(AgentMailBridgeDelivery))).scalars().one()
            row.updated_ts = app_module._naive_utc() - timedelta(seconds=600)
            session.add(row)
            await session.commit()

        newer_flush = await app_module._flush_bridge_deliveries_once(limit=5)
        assert newer_flush["delivered"] == 1
        release.set()
        older_flush = await first_flush
        assert older_flush["superseded"] == 1
        assert calls == 2

        async with get_session() as session:
            row = (await session.execute(select(AgentMailBridgeDelivery))).scalars().one()
            assert row.status == "delivered"
            assert row.remote_message_id == "5252"
            assert row.attempts == 2


@pytest.mark.asyncio
async def test_blank_queued_project_is_blocked_even_after_peer_default_changes(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    monkeypatch.setenv("AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS", "secret")
    calls = []

    async def fake_call_bridge_peer_tool(**kwargs):
        calls.append(kwargs)
        return {"id": 5254}

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", fake_call_bridge_peer_tool)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/Antigravity"})
        await client.call_tool(
            "register_agent",
            {"project_key": "/home/Antigravity", "program": "test", "model": "local-test", "name": "PurpleCanyon"},
        )
        await client.call_tool(
            "upsert_bridge_peer",
            {
                "host_key": "Primus",
                "api_url": "http://127.0.0.1:18766/api/",
                "project_key": "/home/antigravity",
                "auth_token": "secret",
                "bridge_protocol_version": 1,
            },
        )
        sent = await client.call_tool(
            "send_message",
            {
                "project_key": "/home/Antigravity",
                "sender_name": "PurpleCanyon",
                "to": ["RoseStone@Primus"],
                "subject": "Pinned destination",
                "body_md": "The durable delivery must capture its destination project.",
            },
        )
        assert sent.data["bridge_deliveries"][0]["dest_project_key"] == "/home/antigravity"

        async with get_session() as session:
            delivery = (await session.execute(select(AgentMailBridgeDelivery))).scalars().one()
            peer = (await session.execute(select(AgentMailPeer))).scalars().one()
            delivery.dest_project_key = ""
            peer.project_key = "/changed/after/queue"
            session.add_all([delivery, peer])
            await session.commit()

        blocked = await client.call_tool("flush_bridge_deliveries", {"limit": 5})
        assert blocked.data["blocked"] == 1
        assert blocked.data["delivered"] == 0
        assert "BLANK_BRIDGE_PROJECT" in blocked.data["results"][0]["last_error"]
        assert calls == []

        repeated = await client.call_tool("flush_bridge_deliveries", {"limit": 5})
        assert repeated.data["processed"] == 0
        assert calls == []


@pytest.mark.asyncio
async def test_mismatched_outbound_token_is_blocked_then_recovers(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    monkeypatch.setenv("AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS", "wrong-token")
    calls = []

    async def fake_call_bridge_peer_tool(**kwargs):
        calls.append(kwargs)
        return {"id": 5255}

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", fake_call_bridge_peer_tool)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/Antigravity"})
        await client.call_tool(
            "register_agent",
            {"project_key": "/home/Antigravity", "program": "test", "model": "local-test", "name": "PurpleCanyon"},
        )
        await client.call_tool(
            "upsert_bridge_peer",
            {
                "host_key": "Primus",
                "api_url": "http://127.0.0.1:18766/api/",
                "project_key": "/home/antigravity",
                "auth_token": "peer-token",
                "bridge_protocol_version": 1,
            },
        )
        await client.call_tool(
            "send_message",
            {
                "project_key": "/home/Antigravity",
                "sender_name": "PurpleCanyon",
                "to": ["RoseStone@Primus"],
                "subject": "Credential mismatch",
                "body_md": "Do not deliver with an unrecognized token.",
            },
        )

        blocked = await client.call_tool("flush_bridge_deliveries", {"limit": 5})
        assert blocked.data["blocked"] == 1
        assert "does not match configured peer" in blocked.data["results"][0]["last_error"]
        assert calls == []

        monkeypatch.setenv("AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS", "peer-token")
        recovered = await client.call_tool("flush_bridge_deliveries", {"limit": 5})
        assert recovered.data["delivered"] == 1
        assert calls[0]["arguments"]["peer_token"] == "peer-token"


@pytest.mark.asyncio
@pytest.mark.parametrize("recipients", [["TealCove"], ["PurpleCanyon", "TealCove"]])
async def test_inbound_bridge_rejects_noncanonical_recipient_before_persistence(
    isolated_env, monkeypatch, recipients
):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/Antigravity"})
        await client.call_tool(
            "register_agent",
            {"project_key": "/home/Antigravity", "program": "test", "model": "local-test", "name": "PurpleCanyon"},
        )
        await client.call_tool(
            "upsert_bridge_peer",
            {"host_key": "Primus", "auth_token": "secret", "bridge_protocol_version": 1},
        )
        rejected = await client.call_tool(
            "bridge_receive_message",
            {
                "project_key": "/home/Antigravity",
                "to": recipients,
                "subject": "Invalid target",
                "body_md": "must not be stored",
                "source_host": "Primus",
                "source_agent": "RoseStone",
                "source_project_key": "/home/antigravity",
                "peer_token": "secret",
                "external_message_id": "bad-recipient",
            },
            raise_on_error=False,
        )
        assert rejected.is_error is True
        assert "canonical local owner identity" in " ".join(
            getattr(content, "text", "") for content in rejected.content
        )
        async with get_session() as session:
            rows = await session.execute(
                select(Message).where(Message.external_message_id == "bad-recipient")
            )
            assert rows.scalars().all() == []


@pytest.mark.asyncio
async def test_inbound_bridge_rejects_envelope_recipient_mismatch(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/Antigravity"})
        await client.call_tool(
            "register_agent",
            {"project_key": "/home/Antigravity", "program": "test", "model": "local-test", "name": "PurpleCanyon"},
        )
        await client.call_tool(
            "upsert_bridge_peer",
            {"host_key": "Primus", "auth_token": "secret", "bridge_protocol_version": 1},
        )
        rejected = await client.call_tool(
            "bridge_receive_message",
            {
                "project_key": "/home/Antigravity",
                "to": ["PurpleCanyon"],
                "subject": "Mismatched human envelope",
                "body_md": (
                    "<!-- ag-bridge-id: primus:untrusted -->\n"
                    "Cross-system request from Primus agent `RoseStone` to `TealCove`.\n"
                ),
                "source_host": "Primus",
                "source_agent": "RoseStone",
                "source_project_key": "/home/antigravity",
                "peer_token": "secret",
                "external_message_id": "bad-envelope-recipient",
            },
            raise_on_error=False,
        )
        assert rejected.is_error is True
        assert "authenticated local recipient" in " ".join(
            getattr(content, "text", "") for content in rejected.content
        )
        async with get_session() as session:
            rows = await session.execute(
                select(Message).where(Message.external_message_id == "bad-envelope-recipient")
            )
            assert rows.scalars().all() == []
