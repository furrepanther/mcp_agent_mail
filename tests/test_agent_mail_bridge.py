from __future__ import annotations

import hashlib
import sqlite3

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

import mcp_agent_mail.app as app_module
from mcp_agent_mail.app import build_mcp_server
from mcp_agent_mail.db import ensure_schema, get_session
from mcp_agent_mail.models import AgentMailBridgeDelivery

BRIDGE_TOKEN = "agent-mail-test-bridge-token-0123456789"
BRIDGE_API_URL = "http://127.0.0.1:18766/api/"


def _set_bridge_host(monkeypatch, host_key: str) -> tuple[str, str]:
    local_owner = "PurpleCanyon" if host_key == "Datacube" else "RoseStone"
    peer_host = "Primus" if host_key == "Datacube" else "Datacube"
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", host_key)
    monkeypatch.setenv("AGENT_MAIL_AGENT", local_owner)
    monkeypatch.setenv("AGENT_MAIL_BRIDGE_AGENT_NAME", local_owner)
    monkeypatch.setenv(f"AGENT_MAIL_BRIDGE_PEER_TOKEN_{peer_host.upper()}", BRIDGE_TOKEN)
    return local_owner, peer_host


@pytest.fixture(autouse=True)
def canonical_bridge_identity_env(monkeypatch):
    _set_bridge_host(monkeypatch, "Datacube")


async def _upsert_peer(
    client,
    host_key: str,
    *,
    project_key: str | None = None,
    bridge_protocol_version: int = 1,
):
    if project_key is None:
        project_key = "/home/antigravity"
    return await client.call_tool(
        "upsert_bridge_peer",
        {
            "host_key": host_key,
            "api_url": BRIDGE_API_URL,
            "project_key": project_key,
            "auth_token": BRIDGE_TOKEN,
            "bridge_protocol_version": bridge_protocol_version,
        },
    )


def _tool_list(result):
    if hasattr(result, "structured_content") and isinstance(result.structured_content, dict):
        structured = result.structured_content.get("result")
        if isinstance(structured, list):
            return structured
    return list(getattr(result, "data", result))


@pytest.mark.asyncio
async def test_name_at_host_queues_remote_delivery(isolated_env, monkeypatch):
    owner, _ = _set_bridge_host(monkeypatch, "Datacube")
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": owner,
            },
        )

        sent = await client.call_tool(
            "send_message",
            {
                "project_key": "/home/antigravity",
                "sender_name": owner,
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
            {"project_key": "/home/antigravity", "include_remote": True},
        )
        assert identities.data["remote"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_to", [False, True])
async def test_reply_to_bridged_message_routes_to_remote_sender_and_preserves_thread(isolated_env, monkeypatch, explicit_to):
    owner, _ = _set_bridge_host(monkeypatch, "Datacube")
    calls = []

    async def fake_call_bridge_peer_tool(**kwargs):
        calls.append(kwargs)
        return {"id": 4243}

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", fake_call_bridge_peer_tool)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": owner,
            },
        )
        await _upsert_peer(client, "Primus")
        inbound = await client.call_tool(
            "bridge_receive_message",
            {
                "project_key": "/home/antigravity",
                "to": [owner],
                "subject": "Remote work order",
                "body_md": "Please verify the bridge reply path.",
                "source_host": "Primus",
                "source_agent": "RoseStone",
                "source_project_key": "/remote-origin-project",
                "peer_token": BRIDGE_TOKEN,
                "external_message_id": "primus-42",
                "external_thread_id": "primus-thread-42",
                "bridge_dedupe_id": "primus:42:datacube",
            },
        )

        reply_body = "Bridge reply repaired: human-readable evidence is attached to the original thread."
        replied = await client.call_tool(
            "reply_message",
            {
                "project_key": "/home/antigravity",
                "message_id": inbound.data["id"],
                "sender_name": owner,
                "body_md": reply_body,
                **({"to": ["RoseStone"]} if explicit_to else {}),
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
async def test_legacy_mailbox_sender_requires_authenticated_bridge_ingress(isolated_env):
    from mcp_agent_mail.models import Agent

    project_key = "/home/antigravity"
    async with Client(build_mcp_server()) as client:
        project = await client.call_tool("ensure_project", {"human_key": project_key})
        owner = await client.call_tool(
            "register_agent",
            {"project_key": project_key, "name": "PurpleCanyon", "program": "test", "model": "test"},
        )
        await client.call_tool("set_contact_policy", {
            "project_key": project_key, "agent_name": "PurpleCanyon",
            "registration_token": owner.data["registration_token"], "policy": "open",
        })
        # Model the pre-migration database: this alias row can exist in old
        # storage, but current registration must never create it. Drop only
        # the new insert guard while seeding that historical fixture, then
        # restore the guard before exercising any runtime path.
        async with get_session() as db:
            await db.execute(text("DROP TRIGGER IF EXISTS agents_reject_reserved_bridge_identity_insert"))
            try:
                db.add(Agent(project_id=project.data["id"], name="TealCove", program="old relay",
                             model="test", registration_token="historical-test-mailbox"))
                await db.commit()
            finally:
                await db.rollback()
                await db.execute(text("""
                    CREATE TRIGGER IF NOT EXISTS agents_reject_reserved_bridge_identity_insert
                    BEFORE INSERT ON agents
                    WHEN lower(trim(NEW.name)) IN ('tealcove', 'ambergrove', 'greenstone', 'swiftcat')
                    BEGIN SELECT RAISE(ABORT, 'AGENT_MAIL_RESERVED_IDENTITY'); END
                """))
                await db.commit()

        # This is the deployed adapter's ordinary-mail payload shape.
        envelope = {"project_key": project_key, "sender_name": "TealCove",
                    "sender_token": "historical-test-mailbox", "to": ["PurpleCanyon"],
                    "body_md": "Work order delivered by the peer adapter"}
        for _ in range(2):
            with pytest.raises(ToolError, match="Use bridge_receive_message"):
                await client.call_tool("send_message", {**envelope, "subject": "Work order"})
        async with get_session() as db:
            assert (await db.execute(text("SELECT count(*) FROM messages"))).scalar_one() == 0
            assert (await db.execute(text("SELECT count(*) FROM agent_mail_bridge_deliveries"))).scalar_one() == 0
        events = _tool_list(await client.call_tool("list_agent_mail_operational_events", {
            "project_key": project_key, "event_kind": "bridge_ingress", "status": "active",
        }))
        assert [(event["code"], event["occurrences"]) for event in events] == [
            ("BRIDGE_AUTHENTICATED_INGRESS_REQUIRED", 2)
        ]

        await _upsert_peer(client, "Primus")
        delivery = await client.call_tool("bridge_receive_message", {
            "project_key": project_key, "peer_token": BRIDGE_TOKEN, "to": ["PurpleCanyon"],
            "subject": "Work order", "body_md": envelope["body_md"],
            "source_host": "Primus", "source_agent": "RoseStone", "source_project_key": "/home/antigravity",
            "external_message_id": "test-work-order", "bridge_dedupe_id": "primus:test-work-order",
        })
        async with get_session() as db:
            row = (await db.execute(text(
                "SELECT external_sender_host, external_sender_name, external_project_key, "
                "external_message_id, bridge_dedupe_id FROM messages WHERE id=:id"
            ), {"id": delivery.data["id"]})).one()
            assert tuple(row) == ("Primus", "RoseStone", "/home/antigravity", "test-work-order", "primus:test-work-order")
        with pytest.raises(ToolError, match="Use bridge_receive_message"):
            await client.call_tool("reply_message", {**envelope, "message_id": delivery.data["id"]})


@pytest.mark.asyncio
async def test_legacy_transport_reply_does_not_create_local_delivery(isolated_env):
    from mcp_agent_mail.models import Agent, Message, MessageRecipient

    project_key = "/home/antigravity"
    async with Client(build_mcp_server()) as client:
        project = await client.call_tool("ensure_project", {"human_key": project_key})
        owner = await client.call_tool(
            "register_agent",
            {"project_key": project_key, "name": "PurpleCanyon", "program": "test", "model": "test"},
        )
        # This historical row shape exists on Datacube. Its local mailbox and
        # body label lack the authenticated source project required for replies.
        async with get_session() as db:
            await db.execute(text("DROP TRIGGER IF EXISTS agents_reject_reserved_bridge_identity_insert"))
            try:
                sender = Agent(project_id=project.data["id"], name="TealCove", program="relay", model="test")
                db.add(sender)
                await db.flush()
                original = Message(
                    project_id=sender.project_id, sender_id=sender.id,
                    subject="Legacy handoff", body_md="Cross-system request from Primus agent RoseStone.",
                )
                db.add(original)
                await db.flush()
                mid = original.id
                db.add(MessageRecipient(message_id=mid, agent_id=owner.data["id"], kind="to"))
                await db.commit()
            finally:
                await db.rollback()
                await db.execute(text("""
                    CREATE TRIGGER IF NOT EXISTS agents_reject_reserved_bridge_identity_insert
                    BEFORE INSERT ON agents
                    WHEN lower(trim(NEW.name)) IN ('tealcove', 'ambergrove', 'greenstone', 'swiftcat')
                    BEGIN SELECT RAISE(ABORT, 'AGENT_MAIL_RESERVED_IDENTITY'); END
                """))
                await db.commit()

        for addressing in ({}, {"to": ["RoseStone"]}, {"to": ["RoseStone@Primus"]}):
            with pytest.raises(ToolError, match="recorded remote host, sender and project"):
                await client.call_tool("reply_message", {
                    "project_key": project_key, "sender_name": "PurpleCanyon",
                    "message_id": mid, "body_md": "Receipt", **addressing,
                })

        async with get_session() as db:
            assert (await db.execute(text("SELECT count(*) FROM messages"))).scalar_one() == 1
            assert (await db.execute(text("SELECT count(*) FROM agent_mail_bridge_deliveries"))).scalar_one() == 0
            row = (await db.execute(
                text("SELECT code, occurrences FROM agent_mail_operational_events WHERE message_id = :mid"),
                {"mid": mid},
            )).one()
            assert tuple(row) == ("INVALID_REMOTE_PROVENANCE", 3)


@pytest.mark.asyncio
async def test_reply_to_bridged_message_without_remote_project_fails_closed(isolated_env, monkeypatch):
    owner, _ = _set_bridge_host(monkeypatch, "Datacube")
    bridge_calls = []

    async def fake_call_bridge_peer_tool(**kwargs):
        bridge_calls.append(kwargs)
        return {"id": 4243}

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", fake_call_bridge_peer_tool)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": owner,
            },
        )
        await _upsert_peer(client, "Primus")
        failed = await client.call_tool_mcp(
            "bridge_receive_message",
            {
                "project_key": "/home/antigravity",
                "to": [owner],
                "subject": "Remote work order without project provenance",
                "body_md": "This input intentionally omits source_project_key.",
                "source_host": "Primus",
                "source_agent": "RoseStone",
                "peer_token": BRIDGE_TOKEN,
                "external_message_id": "primus-missing-project",
                "external_thread_id": "primus-thread-missing-project",
                "bridge_dedupe_id": "primus:missing-project:datacube",
            },
        )
        error_text = " ".join(getattr(content, "text", "") for content in failed.content)
        assert failed.isError is True
        assert "non-empty peer project key is required" in error_text
        deliveries = await client.call_tool("list_bridge_deliveries", {"dest_host": "Primus"})
        assert deliveries.data == []
        assert bridge_calls == []


@pytest.mark.asyncio
async def test_bridge_receive_preserves_remote_provenance(isolated_env, monkeypatch):
    owner, _ = _set_bridge_host(monkeypatch, "Primus")
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        await _upsert_peer(client, "Datacube")
        registration = await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": owner,
            },
        )
        token = registration.data["registration_token"]

        received = await client.call_tool(
            "bridge_receive_message",
            {
                "project_key": "/home/antigravity",
                "to": [owner],
                "subject": "Inbound",
                "body_md": "from datacube",
                "source_host": "Datacube",
                "source_agent": "PurpleCanyon",
                "source_project_key": "/home/antigravity",
                "peer_token": BRIDGE_TOKEN,
                "external_message_id": "11192",
                "external_thread_id": "thread-1",
                "bridge_dedupe_id": "datacube:11192:rosestone",
                "topic": "cross-system",
            },
        )

        assert received.data["from"] == "PurpleCanyon@Datacube"
        assert received.data["external_sender"]["host"] == "Datacube"
        assert received.data["external_sender"]["name"] == "PurpleCanyon"
        assert received.data["external_sender"]["project_key"] == "/home/antigravity"
        assert received.data["attestation"]["status"] == "legacy_unattested"
        assert received.data["attestation"]["version"] == 0

        inbox = await client.call_tool(
            "fetch_inbox",
            {
                "project_key": "/home/antigravity",
                "agent_name": owner,
                "registration_token": token,
                "include_bodies": True,
                "topic": "cross-system",
            },
        )
        inbox_items = _tool_list(inbox)
        assert inbox_items[0]["from"] == "PurpleCanyon@Datacube"
        assert inbox_items[0]["external_sender"]["name"] == "PurpleCanyon"
        assert inbox_items[0]["external_sender"]["host"] == "Datacube"

        duplicate = await client.call_tool(
            "bridge_receive_message",
            {
                "project_key": "/home/antigravity",
                "to": [owner],
                "subject": "Inbound",
                "body_md": "from datacube",
                "source_host": "Datacube",
                "source_agent": "PurpleCanyon",
                "source_project_key": "/home/antigravity",
                "peer_token": BRIDGE_TOKEN,
                "external_message_id": "11192",
                "bridge_dedupe_id": "datacube:11192:rosestone",
            },
        )
        assert duplicate.data["duplicate"] is True
        assert duplicate.data["id"] == received.data["id"]


@pytest.mark.asyncio
async def test_bridge_receive_attested_digest_is_verified_and_idempotent(isolated_env, monkeypatch):
    owner, _ = _set_bridge_host(monkeypatch, "Primus")
    error_types = []

    def capture_tool_error(_tool_name, error):
        error_types.append(error.error_type)

    monkeypatch.setattr(app_module, "_record_tool_error", capture_tool_error)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        await _upsert_peer(client, "Datacube")
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": owner,
            },
        )
        body = "exact UTF-8 body: cafe\u0301"
        digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
        args = {
            "project_key": "/home/antigravity",
            "to": [owner],
            "subject": "Attested inbound",
            "body_md": body,
            "source_host": "Datacube",
            "source_agent": "PurpleCanyon",
            "source_project_key": "/home/antigravity",
            "peer_token": BRIDGE_TOKEN,
            "external_message_id": "attested-100",
            "bridge_dedupe_id": "datacube:attested-100:rosestone",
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
                "bridge_dedupe_id": "datacube:attested-101:rosestone",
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
                "bridge_dedupe_id": "datacube:attested-102:rosestone",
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
                "bridge_dedupe_id": "datacube:attested-103:rosestone",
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
                "bridge_dedupe_id": "datacube:late-revision:rosestone",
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
                "bridge_dedupe_id": "datacube:late-root:rosestone",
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
                "bridge_dedupe_id": "datacube:bad-digest:rosestone",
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
                local_message_id INTEGER REFERENCES messages(id),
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
            INSERT INTO agent_mail_bridge_deliveries
                (bridge_id, local_message_id, source_host, source_agent, dest_host, dest_agent, status, created_ts, updated_ts)
            VALUES ('legacy-delivery', 999, 'Datacube', 'PurpleCanyon', 'Primus', 'RoseStone',
                    'delivered', '2026-01-01 00:00:00', '2026-01-01 00:00:00');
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
        legacy_notification = (await session.execute(text(
            "SELECT remote_notification_state FROM agent_mail_bridge_deliveries WHERE bridge_id='legacy-delivery'"
        ))).scalar_one()
        repaired_message_id = (await session.execute(text(
            "SELECT local_message_id FROM agent_mail_bridge_deliveries WHERE bridge_id='legacy-delivery'"
        ))).scalar_one()
        repair_event = (await session.execute(text(
            "SELECT status, code, occurrences FROM agent_mail_operational_events "
            "WHERE event_key='db-orphan-message-links-v1'"
        ))).one()
        foreign_key_violations = (await session.execute(text("PRAGMA foreign_key_check"))).all()
        triggers = {
            row[0]
            for row in (
                await session.execute(
                    text(
                        "SELECT name FROM sqlite_master "
                        "WHERE type = 'trigger' "
                        "AND name IN ('messages_legacy_attestation_immutable', 'messages_attested_immutable', "
                        "'agent_mail_message_reference_cleanup')"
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
    assert "remote_notification_state" in delivery_columns
    assert legacy_notification == "legacy_unobserved"
    assert repaired_message_id is None
    assert tuple(repair_event) == ("resolved", "ORPHAN_MESSAGE_LINKS_DETACHED", 1)
    assert foreign_key_violations == []
    assert triggers == {
        "messages_legacy_attestation_immutable",
        "messages_attested_immutable",
        "agent_mail_message_reference_cleanup",
    }


@pytest.mark.asyncio
async def test_message_delete_detaches_delivery_receipt_without_losing_it(isolated_env, monkeypatch):
    owner, _ = _set_bridge_host(monkeypatch, "Datacube")
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "codex",
                "model": "test",
                "name": owner,
            },
        )
        sent = await client.call_tool(
            "send_message",
            {
                "project_key": "/home/antigravity",
                "sender_name": owner,
                "to": ["RoseStone@Primus"],
                "subject": "Retention link test",
                "body_md": "message body remains covered by existing retention behavior",
                "topic": "cross-system",
            },
        )
        delivery = sent.data["bridge_deliveries"][0]
        message_id = delivery["local_message_id"]

        async with get_session() as session:
            await session.execute(
                text("DELETE FROM message_recipients WHERE message_id = :message_id"),
                {"message_id": message_id},
            )
            await session.execute(text("DELETE FROM messages WHERE id = :message_id"), {"message_id": message_id})
            await session.commit()
            retained = (
                await session.execute(
                    text(
                        "SELECT bridge_id, local_message_id, status FROM agent_mail_bridge_deliveries "
                        "WHERE bridge_id = :bridge_id"
                    ),
                    {"bridge_id": delivery["bridge_id"]},
                )
            ).one()
            foreign_key_violations = (await session.execute(text("PRAGMA foreign_key_check"))).all()

        assert retained.bridge_id == delivery["bridge_id"]
        assert retained.local_message_id is None
        assert retained.status == "queued"
        assert foreign_key_violations == []


@pytest.mark.asyncio
async def test_bridge_revision_lineage_is_scoped_to_project_and_remote_provenance(isolated_env, monkeypatch):
    owner, _ = _set_bridge_host(monkeypatch, "Primus")
    server = build_mcp_server()
    async with Client(server) as client:
        await _upsert_peer(client, "Datacube")
        for project_key in ("/home/alpha", "/home/beta"):
            await client.call_tool("ensure_project", {"human_key": project_key})
            await client.call_tool(
                "register_agent",
                {
                    "project_key": project_key,
                    "program": "codex",
                    "model": "gpt-5",
                    "name": owner,
                },
            )

        first_body = "first project revision one"
        await client.call_tool(
            "bridge_receive_message",
            {
                "project_key": "/home/alpha",
                "to": [owner],
                "subject": "Alpha history",
                "body_md": first_body,
                "source_host": "Datacube",
                "source_agent": "PurpleCanyon",
                "source_project_key": "/remote/alpha",
                "peer_token": BRIDGE_TOKEN,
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
                "to": [owner],
                "subject": "Beta correction",
                "body_md": beta_body,
                "source_host": "Datacube",
                "source_agent": "PurpleCanyon",
                "source_project_key": "/remote/beta",
                "peer_token": BRIDGE_TOKEN,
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
    owner, _ = _set_bridge_host(monkeypatch, "Primus")
    server = build_mcp_server()
    async with Client(server) as client:
        await _upsert_peer(client, "Datacube")
        for project_key in ("/home/alpha", "/home/beta"):
            await client.call_tool("ensure_project", {"human_key": project_key})
            await client.call_tool(
                "register_agent",
                {
                    "project_key": project_key,
                    "program": "codex",
                    "model": "gpt-5",
                    "name": owner,
                },
            )

        alpha_body = "alpha attested root"
        await client.call_tool(
            "bridge_receive_message",
            {
                "project_key": "/home/alpha",
                "to": [owner],
                "subject": "Alpha root",
                "body_md": alpha_body,
                "source_host": "Datacube",
                "source_agent": "PurpleCanyon",
                "source_project_key": "/remote/alpha",
                "peer_token": BRIDGE_TOKEN,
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
                "to": [owner],
                "subject": "Beta correction",
                "body_md": beta_body,
                "source_host": "Datacube",
                "source_agent": "PurpleCanyon",
                "source_project_key": "/remote/beta",
                "peer_token": BRIDGE_TOKEN,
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
    owner, _ = _set_bridge_host(monkeypatch, "Primus")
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
        await _upsert_peer(client, "Datacube")
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": owner,
            },
        )
        monkeypatch.setattr(app_module, "_create_message", create_then_simulate_unique_race)
        body = "race-safe attested inbound"
        raced = await client.call_tool(
            "bridge_receive_message",
            {
                "project_key": "/home/antigravity",
                "to": [owner],
                "subject": "Concurrent retry",
                "body_md": body,
                "source_host": "Datacube",
                "source_agent": "PurpleCanyon",
                "source_project_key": "/remote/antigravity",
                "peer_token": BRIDGE_TOKEN,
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
async def test_legacy_history_can_be_superseded_but_not_retroactively_attested(isolated_env, monkeypatch):
    owner, _ = _set_bridge_host(monkeypatch, "Primus")
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        await _upsert_peer(client, "Datacube")
        for name in (owner, "BlueLake"):
            await client.call_tool(
                "register_agent",
                {
                    "project_key": "/home/antigravity",
                    "program": "codex",
                    "model": "gpt-5",
                    "name": name,
                },
            )
        legacy = await client.call_tool(
            "bridge_receive_message",
            {
                "project_key": "/home/antigravity",
                "to": ["BlueLake"],
                "subject": "Legacy 12655",
                "body_md": "legacy body",
                "source_host": "Datacube",
                "source_agent": "PurpleCanyon",
                "source_project_key": "/home/antigravity",
                "peer_token": BRIDGE_TOKEN,
                "external_message_id": "12655",
                "bridge_dedupe_id": "datacube:12655:bluelake",
            },
        )
        legacy_id = legacy.data["id"]
        assert legacy.data["attestation"]["status"] == "legacy_unattested"

        async with get_session() as session:
            await session.execute(text("UPDATE messages SET body_md = 'legacy amendment' WHERE id = :id"), {"id": legacy_id})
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
                    text(
                        "UPDATE messages SET body_sha256 = :digest, revision = 1 "
                        "WHERE id = :id"
                    ),
                    {"digest": "0" * 64, "id": legacy_id},
                )
            await session.rollback()

        superseding = await client.call_tool(
            "send_message",
            {
                "project_key": "/home/antigravity",
                "sender_name": owner,
                "to": ["BlueLake"],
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
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": "PurpleCanyon",
            },
        )
        await _upsert_peer(client, "Primus")
        sent = await client.call_tool(
            "send_message",
            {
                "project_key": "/home/antigravity",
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
    bridge_calls = []

    async def fake_call_bridge_peer_tool(**kwargs):
        bridge_calls.append(kwargs)
        return {"id": 99}

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", fake_call_bridge_peer_tool)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": "PurpleCanyon",
            },
        )
        await _upsert_peer(client, "Primus", bridge_protocol_version=0)
        await client.call_tool(
            "send_message",
            {
                "project_key": "/home/antigravity",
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
async def test_flush_migrated_legacy_delivery_uses_legacy_wire_shape(isolated_env, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    bridge_calls = []

    async def fake_call_bridge_peer_tool(**kwargs):
        bridge_calls.append(kwargs)
        return {"id": 99}

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", fake_call_bridge_peer_tool)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": "PurpleCanyon",
            },
        )
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": "BlueLake",
            },
        )
        await _upsert_peer(client, "Primus")
        legacy = await client.call_tool(
            "bridge_receive_message",
            {
                "project_key": "/home/antigravity",
                "to": ["BlueLake"],
                "subject": "Migrated legacy source",
                "body_md": "legacy body",
                "source_host": "Primus",
                "source_agent": "RoseStone",
                "source_project_key": "/home/primus",
                "peer_token": BRIDGE_TOKEN,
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
                    source_agent="PurpleCanyon",
                    source_project_key="/home/antigravity",
                    dest_host="Primus",
                    dest_agent="RoseStone",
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
    bridge_calls = []

    async def fake_call_bridge_peer_tool(**kwargs):
        bridge_calls.append(kwargs)
        return {"id": 99}

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", fake_call_bridge_peer_tool)
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        for name in ("PurpleCanyon",):
            await client.call_tool(
                "register_agent",
                {
                    "project_key": "/home/antigravity",
                    "program": "codex",
                    "model": "gpt-5",
                    "name": name,
                },
            )
        await _upsert_peer(client, "Primus", project_key="/home/antigravity")
        inbound_body = "remote attested root"
        inbound = await client.call_tool(
            "bridge_receive_message",
            {
                "project_key": "/home/antigravity",
                "to": ["PurpleCanyon"],
                "subject": "Remote root",
                "body_md": inbound_body,
                "source_host": "Primus",
                "source_agent": "RoseStone",
                "source_project_key": "/home/primus",
                "peer_token": BRIDGE_TOKEN,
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
                "project_key": "/home/antigravity",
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
async def test_bridge_receive_peer_token_enforced_when_configured(isolated_env):
    owner = "PurpleCanyon"
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": owner,
            },
        )
        await _upsert_peer(client, "Primus")

        with pytest.raises(ToolError):
            await client.call_tool(
                "bridge_receive_message",
                {
                    "project_key": "/home/antigravity",
                    "to": [owner],
                    "subject": "Inbound",
                    "body_md": "from datacube",
                    "source_host": "Primus",
                    "source_agent": "RoseStone",
                    "source_project_key": "/home/antigravity",
                    "peer_token": "wrong",
                },
            )

        ok = await client.call_tool(
            "bridge_receive_message",
            {
                "project_key": "/home/antigravity",
                    "to": [owner],
                "subject": "Inbound",
                "body_md": "from datacube",
                "source_host": "Primus",
                    "source_agent": "RoseStone",
                    "source_project_key": "/home/antigravity",
                    "peer_token": BRIDGE_TOKEN,
            },
        )
        assert ok.data["from"] == "RoseStone@Primus"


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
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        await client.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "codex",
                "model": "gpt-5",
                "name": "PurpleCanyon",
            },
        )
        await _upsert_peer(client, "Primus")
        sent = await client.call_tool(
            "send_message",
            {
                "project_key": "/home/antigravity",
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

        flushed = await client.call_tool("flush_bridge_deliveries", {"limit": 5})

        assert flushed.data["processed"] == 1
        assert flushed.data["delivered"] == 1
        assert calls[0]["api_url"] == "http://127.0.0.1:18766/api/"
        assert calls[0]["tool_name"] == "bridge_receive_message"
        args = calls[0]["arguments"]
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
        assert delivered["completed_ts"] is not None
