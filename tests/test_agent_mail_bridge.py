from __future__ import annotations

import hashlib
import sqlite3

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError

import mcp_agent_mail.app as app_module
from mcp_agent_mail.app import build_mcp_server
from mcp_agent_mail.db import ensure_schema, get_session
from mcp_agent_mail.models import (
    Agent,
    AgentLink,
    AgentMailBridgeDelivery,
    AgentMailPeer,
    AgentMailRemoteIdentity,
    Message,
)


def _tool_list(result):
    if hasattr(result, "structured_content") and isinstance(result.structured_content, dict):
        structured = result.structured_content.get("result")
        if isinstance(structured, list):
            return structured
    return list(getattr(result, "data", result))


_TEST_PEER_TOKEN = "bridge-test-peer-token"


@pytest.fixture(autouse=True)
def _bridge_identity_configuration(monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_OWNER_IDENTITY", "SwiftCat")
    monkeypatch.delenv("AGENT_MAIL_PEER_RECIPIENT_IDENTITY", raising=False)
    monkeypatch.setenv("AGENT_MAIL_BRIDGE_PEER_TOKEN", _TEST_PEER_TOKEN)


async def _prepare_inbound_peer(source_host: str) -> None:
    await ensure_schema()
    async with get_session() as session:
        result = await session.execute(
            select(AgentMailPeer).where(func.lower(AgentMailPeer.host_key) == source_host.lower())
        )
        peer = result.scalars().first()
        if peer is None:
            peer = AgentMailPeer(
                host_key=source_host,
                display_name=source_host,
                project_key="/remote/default",
                enabled=True,
            )
        peer.auth_token_hash = app_module._hash_bridge_token(_TEST_PEER_TOKEN)
        peer.enabled = True
        if not peer.project_key:
            peer.project_key = "/remote/default"
        session.add(peer)
        await session.commit()


async def _receive_bridge_message(client, arguments, *, raw=False):
    prepared = dict(arguments)
    prepared.setdefault("source_project_key", "/remote/default")
    prepared["peer_token"] = _TEST_PEER_TOKEN
    await _prepare_inbound_peer(str(prepared.get("source_host", "")))
    call_tool = client.call_tool_mcp if raw else client.call_tool
    return await call_tool("bridge_receive_message", prepared)


@pytest.mark.asyncio
async def test_name_at_host_queues_remote_delivery(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/Antigravity"})
        await client.call_tool(
            "upsert_bridge_peer",
            {
                "host_key": "Primus",
                "api_url": "http://127.0.0.1:18766/api/",
                "project_key": "/home/primus",
                "bridge_protocol_version": 1,
            },
        )
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/Antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": "RoseStone",
            },
        )

        sent = await client.call_tool(
            "send_message",
            {
                "project_key": "/home/Antigravity",
                "sender_name": "RoseStone",
                "to": ["SwiftCat@Primus"],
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
        assert bridge["dest_agent"] == "SwiftCat"
        assert bridge["status"] == "queued"

        identities = await client.call_tool(
            "list_identities",
            {"project_key": "/home/Antigravity", "include_remote": True},
        )
        assert any(
            item["host_key"] == "Primus" and item["agent_name"] == "SwiftCat" for item in identities.data["remote"]
        )


@pytest.mark.asyncio
async def test_reply_to_bridged_message_routes_to_remote_sender_and_preserves_thread(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    monkeypatch.setenv("AGENT_MAIL_OWNER_IDENTITY", "RoseStone")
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
                "name": "RoseStone",
            },
        )
        await client.call_tool(
            "upsert_bridge_peer",
            {
                "host_key": "Primus",
                "api_url": "http://127.0.0.1:18766/api/",
                "project_key": "/peer-default-project",
                "bridge_protocol_version": 1,
            },
        )
        inbound = await _receive_bridge_message(
            client,
            {
                "project_key": "/home/Antigravity",
                "to": ["RoseStone"],
                "subject": "Remote work order",
                "body_md": "Please verify the bridge reply path.",
                "source_host": "Primus",
                "source_agent": "SwiftCat",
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
                "sender_name": "RoseStone",
                "body_md": reply_body,
            },
        )

        assert replied.data["reply_to"] == inbound.data["id"]
        assert replied.data["thread_id"] == "primus-thread-42"
        assert replied.data["remote_delivery_state"] == "queued_remote"
        bridge = replied.data["bridge_deliveries"][0]
        assert bridge["dest_host"] == "Primus"
        assert bridge["dest_agent"] == "SwiftCat"
        assert bridge["dest_project_key"] == "/remote-origin-project"

        flushed = await client.call_tool("flush_bridge_deliveries", {"dest_host": "Primus", "limit": 1})
        assert flushed.data["delivered"] == 1
        assert calls[0]["tool_name"] == "bridge_receive_message"
        args = calls[0]["arguments"]
        assert args["to"] == ["SwiftCat"]
        assert args["project_key"] == "/remote-origin-project"
        assert args["body_md"] == reply_body
        assert args["external_thread_id"] == "primus-thread-42"


@pytest.mark.asyncio
async def test_reply_to_bridged_message_without_remote_project_fails_closed(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    monkeypatch.setenv("AGENT_MAIL_OWNER_IDENTITY", "RoseStone")
    bridge_calls = []
    error_types = []

    async def fake_call_bridge_peer_tool(**kwargs):
        bridge_calls.append(kwargs)
        return {"id": 4243}

    def capture_tool_error(_tool_name, error):
        error_types.append(error.error_type)

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", fake_call_bridge_peer_tool)
    monkeypatch.setattr(app_module, "_record_tool_error", capture_tool_error)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/Antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/Antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": "RoseStone",
            },
        )
        await client.call_tool(
            "upsert_bridge_peer",
            {
                "host_key": "Primus",
                "api_url": "http://127.0.0.1:18766/api/",
                "project_key": "/peer-default-project",
                "bridge_protocol_version": 1,
            },
        )
        inbound = await _receive_bridge_message(
            client,
            {
                "project_key": "/home/Antigravity",
                "to": ["RoseStone"],
                "subject": "Legacy bridged message without project provenance",
                "body_md": "This stored legacy row intentionally has no remote project key.",
                "source_host": "Primus",
                "source_agent": "SwiftCat",
                "source_project_key": "/home/primus",
                "external_message_id": "legacy-without-project",
            },
        )
        async with get_session() as session:
            message = await session.get(Message, inbound.data["id"])
            assert message is not None
            message.external_sender_host = "Primus"
            message.external_sender_name = "SwiftCat"
            message.external_project_key = ""
            message.external_thread_id = "primus-thread-missing-project"
            await session.commit()

        before = await client.call_tool("list_bridge_deliveries", {"dest_host": "Primus"})
        failed = await client.call_tool_mcp(
            "reply_message",
            {
                "project_key": "/home/Antigravity",
                "message_id": inbound.data["id"],
                "sender_name": "RoseStone",
                "body_md": "Do not route this reply to the peer default project.",
            },
        )
        error_text = " ".join(getattr(content, "text", "") for content in failed.content)
        after = await client.call_tool("list_bridge_deliveries", {"dest_host": "Primus"})

        assert failed.isError is True
        assert error_types == ["INVALID_REMOTE_PROVENANCE"]
        assert "original remote project key" in error_text
        assert before.data == []
        assert after.data == []
        assert bridge_calls == []


@pytest.mark.asyncio
async def test_bridge_receive_preserves_remote_provenance(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Primus")
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        registration = await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": "SwiftCat",
            },
        )
        token = registration.data["registration_token"]

        received = await _receive_bridge_message(
            client,
            {
                "project_key": "/home/antigravity",
                "to": ["SwiftCat"],
                "subject": "Inbound",
                "body_md": "from datacube",
                "source_host": "Datacube",
                "source_agent": "RoseStone",
                "source_project_key": "/home/Antigravity",
                "external_message_id": "11192",
                "external_thread_id": "thread-1",
                "bridge_dedupe_id": "datacube:11192:swiftcat",
                "topic": "cross-system",
            },
        )

        assert received.data["from"] == "RoseStone@Datacube"
        assert received.data["external_sender"]["host"] == "Datacube"
        assert received.data["external_sender"]["name"] == "RoseStone"
        assert received.data["external_sender"]["project_key"] == "/home/Antigravity"
        assert received.data["attestation"]["status"] == "legacy_unattested"
        assert received.data["attestation"]["version"] == 0

        inbox = await client.call_tool(
            "fetch_inbox",
            {
                "project_key": "/home/antigravity",
                "agent_name": "SwiftCat",
                "registration_token": token,
                "include_bodies": True,
                "topic": "cross-system",
            },
        )
        inbox_items = _tool_list(inbox)
        assert inbox_items[0]["from"] == "SwiftCat"
        assert inbox_items[0]["external_sender"]["name"] == "RoseStone"
        assert inbox_items[0]["external_sender"]["host"] == "Datacube"

        duplicate = await _receive_bridge_message(
            client,
            {
                "project_key": "/home/antigravity",
                "to": ["SwiftCat"],
                "subject": "Inbound",
                "body_md": "from datacube",
                "source_host": "Datacube",
                "source_agent": "RoseStone",
                "source_project_key": "/home/Antigravity",
                "external_message_id": "11192",
                "bridge_dedupe_id": "datacube:11192:swiftcat",
            },
        )
        assert duplicate.data["duplicate"] is True
        assert duplicate.data["id"] == received.data["id"]


@pytest.mark.asyncio
async def test_bridge_receive_attested_digest_is_verified_and_idempotent(isolated_env, monkeypatch):
    error_types = []

    def capture_tool_error(_tool_name, error):
        error_types.append(error.error_type)

    monkeypatch.setattr(app_module, "_record_tool_error", capture_tool_error)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": "SwiftCat",
            },
        )
        body = "exact UTF-8 body: cafe\u0301"
        digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
        args = {
            "project_key": "/home/antigravity",
            "to": ["SwiftCat"],
            "subject": "Attested inbound",
            "body_md": body,
            "source_host": "Datacube",
            "source_agent": "RoseStone",
            "external_message_id": "attested-100",
            "bridge_dedupe_id": "datacube:attested-100:swiftcat",
            "body_sha256": digest,
            "attestation_version": 1,
            "message_revision": 1,
        }
        received = await _receive_bridge_message(client, args)
        assert received.data["attestation"] == {
            "status": "attested",
            "version": 1,
            "body_sha256": digest,
            "revision": 1,
            "supersedes_message_id": None,
        }

        duplicate = await _receive_bridge_message(client, args)
        assert duplicate.data["duplicate"] is True
        assert duplicate.data["id"] == received.data["id"]

        revision_body = "attested revision two"
        non_monotonic = await _receive_bridge_message(
            client,
            {
                **args,
                "external_message_id": "attested-101",
                "bridge_dedupe_id": "datacube:attested-101:swiftcat",
                "body_md": revision_body,
                "body_sha256": hashlib.sha256(revision_body.encode("utf-8")).hexdigest(),
                "message_revision": 1,
                "supersedes_message_id": "attested-100",
            },
            raw=True,
        )
        non_monotonic_error = " ".join(getattr(content, "text", "") for content in non_monotonic.content)
        assert non_monotonic.isError is True
        assert "must be greater than the superseded message revision" in non_monotonic_error

        revised = await _receive_bridge_message(
            client,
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

        same_revision = await _receive_bridge_message(
            client,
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
        conflicting_revision = await _receive_bridge_message(
            client,
            {
                **args,
                "external_message_id": "attested-103",
                "bridge_dedupe_id": "datacube:attested-103:swiftcat",
                "body_md": conflicting_revision_body,
                "body_sha256": hashlib.sha256(conflicting_revision_body.encode("utf-8")).hexdigest(),
                "message_revision": 2,
                "supersedes_message_id": "attested-100",
            },
            raw=True,
        )
        conflicting_error = " ".join(getattr(content, "text", "") for content in conflicting_revision.content)
        assert conflicting_revision.isError is True
        assert "different message at this revision" in conflicting_error

        late_revision_body = "arrives before its parent"
        late_revision = await _receive_bridge_message(
            client,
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
        late_parent = await _receive_bridge_message(
            client,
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
        changed = await _receive_bridge_message(
            client,
            {
                **args,
                "body_md": changed_body,
                "body_sha256": hashlib.sha256(changed_body.encode("utf-8")).hexdigest(),
            },
            raw=True,
        )
        changed_error = " ".join(getattr(content, "text", "") for content in changed.content)
        assert changed.isError is True
        assert "different body attestation or revision data" in changed_error

        bad_digest = await _receive_bridge_message(
            client,
            {
                **args,
                "bridge_dedupe_id": "datacube:bad-digest:swiftcat",
                "body_sha256": "0" * 64,
            },
            raw=True,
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
async def test_bridge_revision_lineage_is_scoped_to_project_and_remote_provenance(isolated_env):
    server = build_mcp_server()
    async with Client(server) as client:
        for project_key in ("/home/alpha", "/home/beta"):
            await client.call_tool("ensure_project", {"human_key": project_key})
            await client.call_tool(
                "register_agent",
                {
                    "project_key": project_key,
                    "program": "codex",
                    "model": "gpt-5",
                    "name": "SwiftCat",
                },
            )

        first_body = "first project revision one"
        await _receive_bridge_message(
            client,
            {
                "project_key": "/home/alpha",
                "to": ["SwiftCat"],
                "subject": "Alpha history",
                "body_md": first_body,
                "source_host": "Datacube",
                "source_agent": "RoseStone",
                "source_project_key": "/remote/alpha",
                "external_message_id": "shared-12655",
                "bridge_dedupe_id": "datacube:alpha:shared-12655",
                "body_sha256": hashlib.sha256(first_body.encode("utf-8")).hexdigest(),
                "attestation_version": 1,
                "message_revision": 1,
            },
        )

        beta_body = "beta legacy correction"
        beta = await _receive_bridge_message(
            client,
            {
                "project_key": "/home/beta",
                "to": ["SwiftCat"],
                "subject": "Beta correction",
                "body_md": beta_body,
                "source_host": "Datacube",
                "source_agent": "AmberGrove",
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
            "name": "AmberGrove",
            "message_id": "shared-12660",
            "project_key": "/remote/beta",
            "thread_id": None,
            "bridge_dedupe_id": "datacube:beta:shared-12660",
        }


@pytest.mark.asyncio
async def test_bridge_dedupe_scope_prevents_cross_project_remote_collision(isolated_env):
    server = build_mcp_server()
    async with Client(server) as client:
        for project_key in ("/home/alpha", "/home/beta"):
            await client.call_tool("ensure_project", {"human_key": project_key})
            await client.call_tool(
                "register_agent",
                {
                    "project_key": project_key,
                    "program": "codex",
                    "model": "gpt-5",
                    "name": "SwiftCat",
                },
            )

        alpha_body = "alpha attested root"
        await _receive_bridge_message(
            client,
            {
                "project_key": "/home/alpha",
                "to": ["SwiftCat"],
                "subject": "Alpha root",
                "body_md": alpha_body,
                "source_host": "Datacube",
                "source_agent": "RoseStone",
                "source_project_key": "/remote/alpha",
                "external_message_id": "shared-12655",
                "bridge_dedupe_id": "datacube:collision",
                "body_sha256": hashlib.sha256(alpha_body.encode("utf-8")).hexdigest(),
                "attestation_version": 1,
                "message_revision": 1,
            },
        )

        beta_body = "beta attested correction"
        beta = await _receive_bridge_message(
            client,
            {
                "project_key": "/home/beta",
                "to": ["SwiftCat"],
                "subject": "Beta correction",
                "body_md": beta_body,
                "source_host": "Datacube",
                "source_agent": "RoseStone",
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
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": "SwiftCat",
            },
        )
        monkeypatch.setattr(app_module, "_create_message", create_then_simulate_unique_race)
        body = "race-safe attested inbound"
        raced = await _receive_bridge_message(
            client,
            {
                "project_key": "/home/antigravity",
                "to": ["SwiftCat"],
                "subject": "Concurrent retry",
                "body_md": body,
                "source_host": "Datacube",
                "source_agent": "RoseStone",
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
async def test_legacy_history_can_be_superseded_but_not_retroactively_attested(isolated_env):
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        registrations = {}
        for name in ("SwiftCat", "RoseStone"):
            registrations[name] = await client.call_tool(
                "register_agent",
                {
                    "project_key": "/home/antigravity",
                    "program": "codex",
                    "model": "gpt-5",
                    "name": name,
                },
            )
        await client.call_tool(
            "macro_contact_handshake",
            {
                "project_key": "/home/antigravity",
                "requester": "RoseStone",
                "target": "SwiftCat",
                "auto_accept": True,
                "requester_registration_token": registrations["RoseStone"].data["registration_token"],
                "target_registration_token": registrations["SwiftCat"].data["registration_token"],
            },
        )
        legacy = await _receive_bridge_message(
            client,
            {
                "project_key": "/home/antigravity",
                "to": ["SwiftCat"],
                "subject": "Legacy 12655",
                "body_md": "legacy body",
                "source_host": "Datacube",
                "source_agent": "RoseStone",
                "external_message_id": "12655",
                "bridge_dedupe_id": "datacube:12655:swiftcat",
            },
        )
        legacy_id = legacy.data["id"]
        assert legacy.data["attestation"]["status"] == "legacy_unattested"

        async with get_session() as session:
            await session.execute(
                text("UPDATE messages SET body_md = 'legacy amendment' WHERE id = :id"), {"id": legacy_id}
            )
            await session.commit()
        async with get_session() as session:
            with pytest.raises(IntegrityError):
                await session.execute(
                    text("UPDATE messages SET attestation_version = 1 WHERE id = :id"),
                    {"id": legacy_id},
                )
            await session.rollback()
        async with get_session() as session:
            with pytest.raises(IntegrityError):
                await session.execute(
                    text("UPDATE messages SET body_sha256 = :digest, revision = 1 WHERE id = :id"),
                    {"digest": "0" * 64, "id": legacy_id},
                )
            await session.rollback()

        superseding = await client.call_tool(
            "send_message",
            {
                "project_key": "/home/antigravity",
                "sender_name": "RoseStone",
                "sender_token": registrations["RoseStone"].data["registration_token"],
                "to": ["SwiftCat"],
                "subject": "Supersedes legacy 12655",
                "body_md": "attested replacement",
                "supersedes_message_id": legacy_id,
            },
        )
        payload = superseding.data["deliveries"][0]["payload"]
        assert payload["attestation"]["status"] == "attested"
        assert payload["attestation"]["revision"] == 1
        assert payload["attestation"]["supersedes_message_id"] == str(legacy_id)

        async with get_session() as session:
            with pytest.raises(IntegrityError):
                await session.execute(
                    text("UPDATE messages SET body_md = 'tampered' WHERE id = :id"),
                    {"id": payload["id"]},
                )
            await session.rollback()


@pytest.mark.asyncio
async def test_bridge_flush_refuses_source_body_mutated_after_queue(isolated_env, monkeypatch):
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
                "name": "RoseStone",
            },
        )
        await client.call_tool(
            "upsert_bridge_peer",
            {
                "host_key": "Primus",
                "api_url": "http://127.0.0.1:18766/api/",
                "project_key": "/home/antigravity",
                "bridge_protocol_version": 1,
            },
        )
        sent = await client.call_tool(
            "send_message",
            {
                "project_key": "/home/Antigravity",
                "sender_name": "RoseStone",
                "to": ["SwiftCat@Primus"],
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
                "name": "RoseStone",
            },
        )
        # The default protocol version is deliberately legacy/unknown.
        await client.call_tool(
            "upsert_bridge_peer",
            {
                "host_key": "Primus",
                "api_url": "http://127.0.0.1:18766/api/",
                "project_key": "/home/antigravity",
            },
        )
        await client.call_tool(
            "send_message",
            {
                "project_key": "/home/Antigravity",
                "sender_name": "RoseStone",
                "to": ["SwiftCat@Primus"],
                "subject": "Attested must not downgrade",
                "body_md": "attested body",
            },
        )

        flushed = await client.call_tool("flush_bridge_deliveries", {"limit": 5})

    assert flushed.data["blocked"] == 1
    assert bridge_calls == []
    assert flushed.data["results"][0]["last_error"] == "bridge peer does not support body attestation"


@pytest.mark.asyncio
async def test_flush_migrated_legacy_delivery_uses_legacy_wire_shape(isolated_env, monkeypatch):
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
                "name": "RoseStone",
            },
        )
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/Antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": "SwiftCat",
            },
        )
        await client.call_tool(
            "upsert_bridge_peer",
            {
                "host_key": "Primus",
                "api_url": "http://127.0.0.1:18766/api/",
                "project_key": "/home/antigravity",
            },
        )
        legacy = await _receive_bridge_message(
            client,
            {
                "project_key": "/home/Antigravity",
                "to": ["SwiftCat"],
                "subject": "Migrated legacy source",
                "body_md": "legacy body",
                "source_host": "Primus",
                "source_agent": "SwiftCat",
                "source_project_key": "/home/primus",
                "external_message_id": "legacy-1",
                "bridge_dedupe_id": "primus:legacy-1",
            },
        )
        async with get_session() as session:
            session.add(
                AgentMailBridgeDelivery(
                    bridge_id="migrated-legacy-bridge",
                    local_message_id=legacy.data["id"],
                    source_host="Datacube",
                    source_agent="RoseStone",
                    source_project_key="/home/Antigravity",
                    dest_host="Primus",
                    dest_agent="SwiftCat",
                    dest_project_key="/home/antigravity",
                    status="queued",
                )
            )
            await session.commit()

        flushed = await client.call_tool("flush_bridge_deliveries", {"limit": 5})

    assert flushed.data["delivered"] == 1
    assert flushed.data["results"][0]["attestation"]["status"] == "legacy_unattested"
    wire_args = bridge_calls[0]["arguments"]
    assert not {"body_sha256", "attestation_version", "message_revision", "supersedes_message_id"}.intersection(
        wire_args
    )


@pytest.mark.asyncio
async def test_bridge_rejects_remote_export_of_cross_origin_supersession(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    monkeypatch.setenv("AGENT_MAIL_OWNER_IDENTITY", "RoseStone")
    bridge_calls = []

    async def fake_call_bridge_peer_tool(**kwargs):
        bridge_calls.append(kwargs)
        return {"id": 99}

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", fake_call_bridge_peer_tool)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/Antigravity"})
        registrations = {}
        for name in ("RoseStone", "SwiftCat"):
            registrations[name] = await client.call_tool(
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
                "bridge_protocol_version": 1,
            },
        )
        inbound_body = "remote attested root"
        inbound = await _receive_bridge_message(
            client,
            {
                "project_key": "/home/Antigravity",
                "to": ["RoseStone"],
                "subject": "Remote root",
                "body_md": inbound_body,
                "source_host": "Primus",
                "source_agent": "SwiftCat",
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
                "sender_name": "RoseStone",
                "sender_token": registrations["RoseStone"].data["registration_token"],
                "to": ["SwiftCat@Primus"],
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
            await session.execute(text("SELECT supersedes_message_id FROM messages WHERE subject = 'Local correction'"))
        ).scalar_one()
    assert stored_supersedes == str(inbound.data["id"])


@pytest.mark.asyncio
async def test_bridge_receive_peer_token_enforced_when_configured(isolated_env):
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": "SwiftCat",
            },
        )
        await client.call_tool(
            "upsert_bridge_peer",
            {"host_key": "Datacube", "display_name": "Datacube", "auth_token": "secret"},
        )

        with pytest.raises(ToolError):
            await client.call_tool(
                "bridge_receive_message",
                {
                    "project_key": "/home/antigravity",
                    "to": ["SwiftCat"],
                    "subject": "Inbound",
                    "body_md": "from datacube",
                    "source_host": "Datacube",
                    "source_agent": "RoseStone",
                    "source_project_key": "/remote/antigravity",
                    "peer_token": "wrong",
                },
            )

        ok = await client.call_tool(
            "bridge_receive_message",
            {
                "project_key": "/home/antigravity",
                "to": ["SwiftCat"],
                "subject": "Inbound",
                "body_md": "from datacube",
                "source_host": "Datacube",
                "source_agent": "RoseStone",
                "source_project_key": "/remote/antigravity",
                "peer_token": "secret",
            },
        )
        assert ok.data["from"] == "RoseStone@Datacube"


@pytest.mark.asyncio
async def test_flush_bridge_deliveries_pushes_to_configured_peer(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    calls = []

    async def fake_call_bridge_peer_tool(**kwargs):
        calls.append(kwargs)
        return {"id": 4242}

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
                "name": "RoseStone",
            },
        )
        await client.call_tool(
            "upsert_bridge_peer",
            {
                "host_key": "Primus",
                "api_url": "http://127.0.0.1:18766/api/",
                "project_key": "/home/antigravity",
                "bridge_protocol_version": 1,
            },
        )
        sent = await client.call_tool(
            "send_message",
            {
                "project_key": "/home/Antigravity",
                "sender_name": "RoseStone",
                "to": ["SwiftCat@Primus"],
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

        flushed = await client.call_tool("flush_bridge_deliveries", {"limit": 5})

        assert flushed.data["processed"] == 1
        assert flushed.data["delivered"] == 1
        assert calls[0]["api_url"] == "http://127.0.0.1:18766/api/"
        assert calls[0]["tool_name"] == "bridge_receive_message"
        args = calls[0]["arguments"]
        assert args["project_key"] == "/home/antigravity"
        assert args["to"] == ["SwiftCat"]
        assert args["source_host"] == "Datacube"
        assert args["source_agent"] == "RoseStone"
        assert args["bridge_id"] == bridge_id
        assert args["bridge_dedupe_id"] == f"Datacube:{local_message_id}:Primus:SwiftCat"
        assert args["body_sha256"] == snapshot["body_sha256"]
        assert args["attestation_version"] == 1
        assert args["message_revision"] == 1
        assert args["supersedes_message_id"] is None

        deliveries = await client.call_tool("list_bridge_deliveries", {"status": "delivered"})
        delivered = _tool_list(deliveries)[0]
        assert delivered["remote_message_id"] == "4242"
        assert delivered["completed_ts"] is not None


@pytest.mark.asyncio
async def test_bridge_receive_fails_closed_for_unknown_disabled_tokenless_and_wrong_token_peers(isolated_env):
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "workx",
                "model": "local",
                "name": "SwiftCat",
            },
        )
        base = {
            "project_key": "/home/antigravity",
            "to": ["SwiftCat"],
            "subject": "Authenticated inbound",
            "body_md": "peer-auth failure test",
            "source_agent": "RoseStone",
            "source_project_key": "/remote/primus",
            "external_message_id": "auth-test-1",
        }
        with pytest.raises(ToolError):
            await client.call_tool("bridge_receive_message", {**base, "source_host": "UnknownHost", "peer_token": "x"})

        await client.call_tool(
            "upsert_bridge_peer",
            {"host_key": "DisabledHost", "auth_token": "secret", "enabled": False},
        )
        with pytest.raises(ToolError):
            await client.call_tool(
                "bridge_receive_message", {**base, "source_host": "DisabledHost", "peer_token": "secret"}
            )

        await client.call_tool("upsert_bridge_peer", {"host_key": "TokenlessHost", "enabled": True})
        with pytest.raises(ToolError):
            await client.call_tool(
                "bridge_receive_message", {**base, "source_host": "TokenlessHost", "peer_token": "anything"}
            )

        await client.call_tool(
            "upsert_bridge_peer",
            {"host_key": "Primus", "auth_token": "expected-secret", "enabled": True},
        )
        with pytest.raises(ToolError):
            await client.call_tool("bridge_receive_message", {**base, "source_host": "Primus", "peer_token": "wrong"})

        with pytest.raises(ToolError):
            await client.call_tool(
                "bridge_receive_message",
                {**base, "source_host": "Primus", "source_project_key": " ", "peer_token": "expected-secret"},
            )

        async with get_session() as session:
            names = (await session.execute(select(AgentMailRemoteIdentity))).scalars().all()
            messages = (await session.execute(select(func.count()).select_from(Message))).scalar_one()
        assert names == []
        assert messages == 0


@pytest.mark.asyncio
async def test_bridge_receive_uses_only_configured_owner_and_peer_identity(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_OWNER_IDENTITY", "PurpleCanyon")
    monkeypatch.setenv("AGENT_MAIL_PEER_RECIPIENT_IDENTITY", "RoseStone")
    server = build_mcp_server()
    async with Client(server) as client:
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
        await client.call_tool("upsert_bridge_peer", {"host_key": "Primus", "auth_token": "peer-secret"})
        base = {
            "project_key": "/home/antigravity",
            "subject": "Canonical identity check",
            "body_md": "trusted payload",
            "source_host": "Primus",
            "source_project_key": "/home/primus",
            "peer_token": "peer-secret",
        }
        with pytest.raises(ToolError):
            await client.call_tool("bridge_receive_message", {**base, "to": ["SwiftCat"], "source_agent": "RoseStone"})
        with pytest.raises(ToolError):
            await client.call_tool(
                "bridge_receive_message",
                {**base, "to": ["PurpleCanyon"], "source_agent": "SwiftCat"},
            )

        received = await client.call_tool(
            "bridge_receive_message",
            {**base, "to": ["PurpleCanyon"], "source_agent": "RoseStone"},
        )
        assert received.data["from"] == "RoseStone@Primus"
        assert received.data["to"] == ["PurpleCanyon"]
        async with get_session() as session:
            names = [agent.name for agent in (await session.execute(select(Agent))).scalars().all()]
        assert names == ["PurpleCanyon"]


@pytest.mark.asyncio
async def test_send_message_rejects_stale_peer_identity_before_writing(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    monkeypatch.setenv("AGENT_MAIL_OWNER_IDENTITY", "PurpleCanyon")
    monkeypatch.setenv("AGENT_MAIL_PEER_RECIPIENT_IDENTITY", "RoseStone")
    server = build_mcp_server()
    async with Client(server) as client:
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
        await client.call_tool(
            "upsert_bridge_peer",
            {"host_key": "Primus", "project_key": "/home/primus", "api_url": "http://peer.invalid/api/"},
        )
        with pytest.raises(ToolError):
            await client.call_tool(
                "send_message",
                {
                    "project_key": "/home/antigravity",
                    "sender_name": "PurpleCanyon",
                    "to": ["SwiftCat@Primus"],
                    "subject": "Must not drift",
                    "body_md": "stale target is rejected before persistence",
                },
            )
        async with get_session() as session:
            message_count = (await session.execute(select(func.count()).select_from(Message))).scalar_one()
        assert message_count == 0


@pytest.mark.asyncio
async def test_bridge_queue_requires_project_and_blocks_without_outbound_token(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    monkeypatch.setenv("AGENT_MAIL_OWNER_IDENTITY", "PurpleCanyon")
    monkeypatch.setenv("AGENT_MAIL_PEER_RECIPIENT_IDENTITY", "RoseStone")
    for env_name in app_module._bridge_peer_token_env_names("Primus"):
        monkeypatch.delenv(env_name, raising=False)
    calls = []

    async def fake_call_bridge_peer_tool(**kwargs):
        calls.append(kwargs)
        return {"id": 99}

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", fake_call_bridge_peer_tool)
    server = build_mcp_server()
    async with Client(server) as client:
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
        await client.call_tool(
            "upsert_bridge_peer",
            {"host_key": "Primus", "project_key": "", "api_url": "http://peer.invalid/api/"},
        )
        with pytest.raises(ToolError):
            await client.call_tool(
                "send_message",
                {
                    "project_key": "/home/antigravity",
                    "sender_name": "PurpleCanyon",
                    "to": ["RoseStone@Primus"],
                    "subject": "Blank project must fail",
                    "body_md": "do not persist",
                },
            )
        async with get_session() as session:
            assert (await session.execute(select(func.count()).select_from(Message))).scalar_one() == 0

        await client.call_tool(
            "upsert_bridge_peer",
            {
                "host_key": "Primus",
                "project_key": "/home/primus",
                "api_url": "http://peer.invalid/api/",
                "bridge_protocol_version": 1,
            },
        )
        sent = await client.call_tool(
            "send_message",
            {
                "project_key": "/home/antigravity",
                "sender_name": "PurpleCanyon",
                "to": ["RoseStone@Primus"],
                "subject": "Token absent",
                "body_md": "persist a visible blocked delivery",
            },
        )
        assert sent.data["remote_delivery_state"] == "blocked_remote"
        delivery = sent.data["bridge_deliveries"][0]
        assert delivery["dest_project_key"] == "/home/primus"
        assert delivery["status"] == "blocked"
        assert "authentication token is not configured" in delivery["last_error"]
        flushed = await client.call_tool("flush_bridge_deliveries", {"dest_host": "Primus", "limit": 5})
        assert flushed.data["blocked"] == 0  # no state transition occurred in this flush
        assert flushed.data["blocked_total"] == 1
        assert calls == []

        monkeypatch.setenv("AGENT_MAIL_BRIDGE_PEER_TOKEN", _TEST_PEER_TOKEN)
        recovered = await client.call_tool("flush_bridge_deliveries", {"dest_host": "Primus", "limit": 5})
        assert recovered.data["delivered"] == 1
        assert recovered.data["blocked_total"] == 0
        assert recovered.data["results"][0]["bridge_id"] == delivery["bridge_id"]


@pytest.mark.asyncio
async def test_bridge_delivery_retries_and_recovers_same_durable_record(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    calls = []

    async def flaky_call_bridge_peer_tool(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise TimeoutError("peer response timed out")
        if len(calls) == 2:
            return {"status": "accepted without a message id"}
        return {"id": 4248}

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", flaky_call_bridge_peer_tool)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/Antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/Antigravity",
                "program": "workx",
                "model": "local",
                "name": "RoseStone",
            },
        )
        await client.call_tool(
            "upsert_bridge_peer",
            {
                "host_key": "Primus",
                "api_url": "http://peer.invalid/api/",
                "project_key": "/home/primus",
                "bridge_protocol_version": 1,
            },
        )
        sent = await client.call_tool(
            "send_message",
            {
                "project_key": "/home/Antigravity",
                "sender_name": "RoseStone",
                "to": ["SwiftCat@Primus"],
                "subject": "Retry evidence",
                "body_md": "same durable delivery must recover",
            },
        )
        queued = sent.data["bridge_deliveries"][0]
        first = await client.call_tool("flush_bridge_deliveries", {"dest_host": "Primus", "limit": 1})
        assert first.data["retry"] == 1
        retry_row = _tool_list(await client.call_tool("list_bridge_deliveries", {"status": "retry"}))[0]
        assert retry_row["bridge_id"] == queued["bridge_id"]
        assert retry_row["attempts"] == 1
        assert "timed out" in retry_row["last_error"]

        second = await client.call_tool("flush_bridge_deliveries", {"dest_host": "Primus", "limit": 1})
        assert second.data["retry"] == 1
        assert second.data["delivered"] == 0
        retry_row = _tool_list(await client.call_tool("list_bridge_deliveries", {"status": "retry"}))[0]
        assert retry_row["bridge_id"] == queued["bridge_id"]
        assert "no valid message receipt" in retry_row["last_error"]

        third = await client.call_tool("flush_bridge_deliveries", {"dest_host": "Primus", "limit": 1})
        assert third.data["delivered"] == 1
        delivered = _tool_list(await client.call_tool("list_bridge_deliveries", {"status": "delivered"}))[0]
        assert delivered["bridge_id"] == queued["bridge_id"]
        assert delivered["attempts"] == 3
        assert delivered["remote_message_id"] == "4248"
        assert calls[0]["arguments"]["peer_token"] == _TEST_PEER_TOKEN
        assert all(call["arguments"]["bridge_id"] == calls[0]["arguments"]["bridge_id"] for call in calls)


@pytest.mark.asyncio
async def test_contact_auto_accept_requires_target_registration_token_and_does_not_create_targets(isolated_env):
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        requester = await client.call_tool(
            "register_agent",
            {"project_key": "/home/antigravity", "program": "workx", "model": "local", "name": "BlueCastle"},
        )
        target = await client.call_tool(
            "register_agent",
            {"project_key": "/home/antigravity", "program": "workx", "model": "local", "name": "GreenLantern"},
        )
        with pytest.raises(ToolError):
            await client.call_tool(
                "macro_contact_handshake",
                {
                    "project_key": "/home/antigravity",
                    "requester": "BlueCastle",
                    "target": "GreenLantern",
                    "auto_accept": True,
                    "requester_registration_token": requester.data["registration_token"],
                },
            )
        with pytest.raises(ToolError):
            await client.call_tool(
                "macro_contact_handshake",
                {
                    "project_key": "/home/antigravity",
                    "requester": "BlueCastle",
                    "target": "GreenLantern",
                    "auto_accept": True,
                    "requester_registration_token": requester.data["registration_token"],
                    "target_registration_token": "incorrect-token",
                },
            )
        with pytest.raises(ToolError):
            await client.call_tool(
                "macro_contact_handshake",
                {
                    "project_key": "/home/antigravity",
                    "requester": "BlueCastle",
                    "target": "MissingTarget",
                    "auto_accept": True,
                    "register_if_missing": True,
                    "requester_registration_token": requester.data["registration_token"],
                    "target_registration_token": "incorrect-token",
                },
            )
        async with get_session() as session:
            link_count = (await session.execute(select(func.count()).select_from(AgentLink))).scalar_one()
            agent_count = (await session.execute(select(func.count()).select_from(Agent))).scalar_one()
        assert link_count == 0
        assert agent_count == 2

        approved = await client.call_tool(
            "macro_contact_handshake",
            {
                "project_key": "/home/antigravity",
                "requester": "BlueCastle",
                "target": "GreenLantern",
                "auto_accept": True,
                "requester_registration_token": requester.data["registration_token"],
                "target_registration_token": target.data["registration_token"],
            },
        )
        assert approved.data["request"]["status"] == "approved"


@pytest.mark.asyncio
async def test_cross_project_auto_accept_requires_target_token_before_creating_request(isolated_env):
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/sender"})
        await client.call_tool("ensure_project", {"human_key": "/receiver"})
        requester = await client.call_tool(
            "register_agent",
            {"project_key": "/sender", "program": "workx", "model": "local", "name": "BlueCastle"},
        )
        target = await client.call_tool(
            "register_agent",
            {"project_key": "/receiver", "program": "workx", "model": "local", "name": "GreenLantern"},
        )
        args = {
            "project_key": "/sender",
            "to_project": "/receiver",
            "requester": "BlueCastle",
            "target": "GreenLantern",
            "auto_accept": True,
            "requester_registration_token": requester.data["registration_token"],
        }
        for bad_token in (None, "incorrect-token"):
            with pytest.raises(ToolError):
                await client.call_tool("macro_contact_handshake", {**args, "target_registration_token": bad_token})
        async with get_session() as session:
            link_count = (await session.execute(select(func.count()).select_from(AgentLink))).scalar_one()
            message_count = (await session.execute(select(func.count()).select_from(Message))).scalar_one()
        assert link_count == 0
        assert message_count == 0

        result = await client.call_tool(
            "macro_contact_handshake", {**args, "target_registration_token": target.data["registration_token"]}
        )
        assert result.data["response"]["approved"] is True


def test_bridge_rejects_mcp_tool_error_response():
    response = '{"jsonrpc":"2.0","id":1,"result":{"isError":true,"content":[{"type":"text","text":"failed"}]}}'
    with pytest.raises(RuntimeError, match="tool error"):
        app_module._parse_mcp_tool_payload(response)
