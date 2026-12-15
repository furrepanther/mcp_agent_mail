from __future__ import annotations

import asyncio
import contextlib
import json
import socket
from contextlib import asynccontextmanager

import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastmcp import Client
from fastmcp.exceptions import ToolError

import mcp_agent_mail.app as app_module
import mcp_agent_mail.storage as storage_module
from mcp_agent_mail.app import ToolExecutionError, build_mcp_server

TOKEN = "bridge-test-token-" + ("x" * 40)
BODY = (
    "<!-- ag-bridge-id: primus:test -->\n"
    "Cross-system request from Primus agent \x60RoseStone\x60 to \x60PurpleCanyon\x60.\n"
    "\nPlease review the authenticated request."
)


def configure(monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    monkeypatch.setenv("AGENT_MAIL_AGENT", "PurpleCanyon")
    monkeypatch.setenv("AGENT_MAIL_BRIDGE_AGENT_NAME", "PurpleCanyon")
    monkeypatch.setenv("AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS", TOKEN)


async def setup(client):
    await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
    registration = await client.call_tool(
        "register_agent",
        {
            "project_key": "/home/antigravity",
            "program": "codex-cli",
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
            "auth_token": TOKEN,
            "bridge_protocol_version": 1,
        },
    )
    return registration.data["registration_token"]


def receive_args(**overrides):
    args = {
        "project_key": "/home/antigravity",
        "to": ["PurpleCanyon"],
        "subject": "Bridge test",
        "body_md": BODY,
        "source_host": "Primus",
        "source_agent": "RoseStone",
        "source_project_key": "/home/antigravity",
        "external_message_id": "primus-test-1",
        "bridge_dedupe_id": "primus:test:1",
        "peer_token": TOKEN,
    }
    args.update(overrides)
    return args


def tool_rows(result):
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict) and isinstance(structured.get("result"), list):
        return structured["result"]
    raw = getattr(result, "data", result)
    if hasattr(raw, "root"):
        raw = raw.root
    values = list(raw) if not isinstance(raw, list) else raw
    normalized = []
    for value in values:
        while hasattr(value, "root"):
            value = value.root
        if hasattr(value, "model_dump"):
            value = value.model_dump()
        normalized.append(value)
    return normalized


@pytest.mark.asyncio
async def test_body_author_and_transport_mailbox_are_separate(isolated_env, monkeypatch):
    configure(monkeypatch)
    server = build_mcp_server()
    async with Client(server) as client:
        await setup(client)
        result = await client.call_tool(
            "bridge_receive_message",
            receive_args(source_agent="TealCove", transport_mailbox=None),
        )
    assert result.data["from"] == "RoseStone@Primus"
    assert result.data["external_sender"]["name"] == "RoseStone"
    assert result.data["external_sender"]["transport_mailbox"] == "TealCove"


@pytest.mark.asyncio
async def test_tealcove_without_rosestone_body_is_audited_without_creating_mail(isolated_env, monkeypatch):
    configure(monkeypatch)
    server = build_mcp_server()
    async with Client(server) as client:
        await setup(client)
        with pytest.raises(ToolError):
            await client.call_tool(
                "bridge_receive_message",
                receive_args(body_md="Unattributed body", source_agent="TealCove"),
            )
        events = await client.call_tool(
            "list_agent_mail_operational_events",
            {"project_key": "/home/antigravity", "status": "active"},
        )
        identities = await client.call_tool(
            "list_identities", {"project_key": "/home/antigravity", "include_remote": True}
        )
        from sqlalchemy import select

        async with app_module.get_session() as session:
            messages = await session.execute(select(app_module.Message))
            assert messages.scalars().all() == []
    rows = tool_rows(events)
    assert len(rows) == 1
    assert rows[0]["code"] == "BRIDGE_SOURCE_PROVENANCE_UNVERIFIABLE"
    assert identities.data["remote"] == []


@pytest.mark.asyncio
async def test_bad_peer_token_is_audited_and_creates_no_remote_identity(isolated_env, monkeypatch):
    configure(monkeypatch)
    server = build_mcp_server()
    async with Client(server) as client:
        await setup(client)
        with pytest.raises(ToolError):
            await client.call_tool(
                "bridge_receive_message",
                receive_args(peer_token=None, external_message_id="invalid-auth"),
            )
        with pytest.raises(ToolError):
            await client.call_tool(
                "bridge_receive_message",
                receive_args(peer_token=None, external_message_id="invalid-auth-retry"),
            )
        identities = await client.call_tool(
            "list_identities", {"project_key": "/home/antigravity", "include_remote": True}
        )
        events = await client.call_tool(
            "list_agent_mail_operational_events",
            {"project_key": "/home/antigravity", "event_kind": "bridge_receive", "status": "active"},
        )
    assert identities.data["remote"] == []
    rows = tool_rows(events)
    assert len(rows) == 1
    assert rows[0]["code"] == "PEER_AUTHENTICATION_FAILED"
    assert rows[0]["occurrences"] == 2
    assert rows[0]["occurrences"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("overrides", "expected_code"),
    [
        ({"source_agent": "SwiftCat"}, "BRIDGE_RETIRED_IDENTITY"),
        ({"source_project_key": ""}, "BRIDGE_PEER_PROJECT_REQUIRED"),
        ({"source_project_key": "/home/Antigravity"}, "BRIDGE_PEER_PROJECT_MISMATCH"),
        ({"project_key": ""}, "BRIDGE_LOCAL_PROJECT_REQUIRED"),
        ({"project_key": "/home/Antigravity"}, "BRIDGE_LOCAL_PROJECT_MISMATCH"),
        ({"project_key": "/home/other-project"}, "BRIDGE_LOCAL_PROJECT_MISMATCH"),
    ],
)
async def test_bridge_receive_rejects_retired_owner_and_invalid_peer_projects(
    isolated_env, monkeypatch, overrides, expected_code
):
    from sqlalchemy import select

    configure(monkeypatch)
    async with Client(build_mcp_server()) as client:
        await setup(client)
        with pytest.raises(ToolError):
            await client.call_tool("bridge_receive_message", receive_args(**overrides))
        events = await client.call_tool(
            "list_agent_mail_operational_events",
            {"project_key": "/home/antigravity", "event_kind": "bridge_receive", "status": "active"},
        )
        async with app_module.get_session() as session:
            messages = await session.execute(select(app_module.Message))
            assert messages.scalars().all() == []

    rows = tool_rows(events)
    assert len(rows) == 1
    assert rows[0]["code"] == expected_code


@pytest.mark.asyncio
async def test_peer_route_rejects_case_drifted_project_before_registration(isolated_env, monkeypatch):
    configure(monkeypatch)
    async with Client(build_mcp_server()) as client:
        await client.call_tool("ensure_project", {"human_key": "/home/antigravity"})
        await client.call_tool("register_agent", {
            "project_key": "/home/antigravity", "program": "workx", "model": "test", "name": "PurpleCanyon",
        })
        with pytest.raises(ToolError, match="BRIDGE_PEER_PROJECT_MISMATCH"):
            await client.call_tool("upsert_bridge_peer", {
                "host_key": "Primus", "api_url": "http://127.0.0.1:18766/api/",
                "project_key": "/home/Antigravity", "auth_token": TOKEN, "bridge_protocol_version": 1,
            })


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("destination", "expected_code"),
    [
        ("/home/Antigravity", "BRIDGE_PEER_PROJECT_MISMATCH"),
        ("/forged-project", "BRIDGE_PEER_PROJECT_UNATTESTED"),
    ],
)
async def test_peer_route_rejects_unvalidated_persisted_destination(
    isolated_env, monkeypatch, destination, expected_code
):
    configure(monkeypatch)
    calls = []

    async def should_not_send(**kwargs):
        calls.append(kwargs)
        return {"id": 512}

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", should_not_send)
    async with Client(build_mcp_server()) as client:
        await setup(client)
        sent = await client.call_tool("send_message", {
            "project_key": "/home/antigravity", "sender_name": "PurpleCanyon",
            "to": ["RoseStone@Primus"], "subject": "Route guard", "body_md": "Do not send to stale project.",
        })
        row_id = sent.data["bridge_deliveries"][0]["id"]
        async with app_module.get_session() as session:
            row = await session.get(app_module.AgentMailBridgeDelivery, row_id)
            row.dest_project_key = destination
            await session.commit()
        result = await app_module._flush_bridge_deliveries_once(limit=1)

    assert result["blocked"] == 1
    assert calls == []
    assert expected_code in result["results"][0]["last_error"]


@pytest.mark.asyncio
async def test_bridge_receive_rejects_case_drifted_persisted_peer_route(isolated_env, monkeypatch):
    from sqlalchemy import select

    configure(monkeypatch)
    async with Client(build_mcp_server()) as client:
        await setup(client)
        async with app_module.get_session() as session:
            peer = (await session.execute(select(app_module.AgentMailPeer))).scalar_one()
            peer.project_key = "/home/Antigravity"
            await session.commit()
        with pytest.raises(ToolError, match="BRIDGE_PEER_PROJECT_MISMATCH"):
            await client.call_tool("bridge_receive_message", receive_args())
        events = await client.call_tool(
            "list_agent_mail_operational_events",
            {"project_key": "/home/antigravity", "event_kind": "bridge_receive", "status": "active"},
        )
        async with app_module.get_session() as session:
            messages = await session.execute(select(app_module.Message))
            assert messages.scalars().all() == []

    rows = tool_rows(events)
    assert len(rows) == 1
    assert rows[0]["code"] == "BRIDGE_PEER_PROJECT_MISMATCH"


@pytest.mark.asyncio
async def test_notification_failure_is_returned_and_persisted(isolated_env, monkeypatch):
    configure(monkeypatch)
    monkeypatch.setenv("NOTIFICATIONS_ENABLED", "true")
    server = build_mcp_server()

    async def fail_notification(*_args, **_kwargs):
        raise RuntimeError("notification sink unavailable")

    monkeypatch.setattr(app_module, "emit_notification_signal", fail_notification)
    async with Client(server) as client:
        await setup(client)
        result = await client.call_tool("bridge_receive_message", receive_args())
        events = await client.call_tool(
            "list_agent_mail_operational_events",
            {"project_key": "/home/antigravity", "event_kind": "notification", "status": "active"},
        )
    assert result.data["notification_state"] == "failed"
    assert result.data["alerts"][0]["code"] == "BRIDGE_NOTIFICATION_NOT_CONFIRMED"
    rows = tool_rows(events)
    assert len(rows) == 1
    assert rows[0]["message_id"] == result.data["id"]


@pytest.mark.asyncio
async def test_remote_route_rejects_retired_identity_and_unknown_host(isolated_env, monkeypatch):
    configure(monkeypatch)
    async with Client(build_mcp_server()) as client:
        await client.call_tool("ensure_project", {"human_key": "/tmp/mail-peer-project"})
    local, remote = await app_module._partition_bridge_recipients(
        ["BlueLake@/tmp/mail-peer-project", "RoseStone@Primus"], "cc"
    )
    assert local == ["project:tmp-mail-peer-project#BlueLake"]
    assert [(r["host_key"], r["agent_name"], r["kind"]) for r in remote] == [("Primus", "RoseStone", "cc")]
    with pytest.raises(ToolExecutionError) as qualified:
        await app_module._partition_bridge_recipients(["project:tmp-mail-peer-project#SwiftCat"], "bcc")
    assert qualified.value.error_type == "BRIDGE_RETIRED_IDENTITY"
    with pytest.raises(ToolExecutionError) as retired:
        await app_module._partition_bridge_recipients(["SwiftCat@Primus"], "to")
    assert retired.value.error_type == "BRIDGE_RETIRED_IDENTITY"
    with pytest.raises(ToolExecutionError) as unknown:
        await app_module._partition_bridge_recipients(["RoseStone@Unconfigured"], "to")
    assert unknown.value.error_type == "BRIDGE_PEER_HOST_MISMATCH"
    with pytest.raises(ToolExecutionError) as transport:
        await app_module._partition_bridge_recipients(["TealCove"], "to")
    assert transport.value.error_type == "BRIDGE_TRANSPORT_IDENTITY_MISUSED"
    with pytest.raises(ToolExecutionError) as endpoint:
        app_module._validate_bridge_api_url("https://example.com/api/")
    assert endpoint.value.error_type == "BRIDGE_ENDPOINT_NOT_LOCAL"


def test_async_file_lock_destructor_is_safe_during_module_teardown(tmp_path, monkeypatch):
    lock = storage_module.AsyncFileLock(tmp_path / "shutdown.lock")
    with storage_module._LOCK_INSTANCES_GUARD:
        storage_module._ACTIVE_LOCK_INSTANCES.pop(id(lock), None)
    monkeypatch.setattr(storage_module, "_LOCK_INSTANCES_GUARD", None)
    monkeypatch.setattr(storage_module, "_ACTIVE_LOCK_INSTANCES", None)
    lock.__del__()


@pytest.mark.asyncio
async def test_failed_sends_do_not_create_identities_or_approve_contacts(isolated_env, monkeypatch):
    from sqlalchemy import select

    from mcp_agent_mail.db import get_session
    from mcp_agent_mail.models import Agent, AgentLink

    configure(monkeypatch)
    monkeypatch.setenv("MESSAGING_AUTO_REGISTER_RECIPIENTS", "true")
    monkeypatch.setenv("MESSAGING_AUTO_HANDSHAKE_ON_BLOCK", "true")
    async with Client(build_mcp_server()) as client:
        token = await setup(client)
        await client.call_tool("ensure_project", {"human_key": "/tmp/destination"})
        for project in ("/home/antigravity", "/tmp/destination"):
            await client.call_tool("register_agent", {
                "project_key": project, "program": "test", "model": "test", "name": "BlueLake",
            })
        async with get_session() as session:
            agents_before = (await session.execute(select(Agent.id, Agent.name).order_by(Agent.id))).all()
        for dest in ("RedStone", "RedStone@/tmp/destination", "BlueLake", "BlueLake@/tmp/destination") * 2:
            with pytest.raises(ToolError, match=r"(Unable to send message|Contact approval required)"):
                await client.call_tool("send_message", {
                    "project_key": "/home/antigravity", "sender_name": "PurpleCanyon", "sender_token": token,
                    "to": [dest], "subject": "retry", "body_md": "test", "auto_contact_if_blocked": True,
                })
        async with get_session() as session:
            assert (await session.execute(select(Agent.id, Agent.name).order_by(Agent.id))).all() == agents_before
            assert (await session.execute(select(AgentLink.id))).all() == []


@pytest.mark.asyncio
async def test_concurrent_flush_has_single_atomic_claim(isolated_env, monkeypatch):
    configure(monkeypatch)
    server = build_mcp_server()
    started = asyncio.Event()
    release = asyncio.Event()
    calls = []

    async def slow_peer(**kwargs):
        calls.append(kwargs)
        started.set()
        await release.wait()
        return {"id": 511}

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", slow_peer)
    async with Client(server) as client:
        await setup(client)
        await client.call_tool(
            "send_message",
            {
                "project_key": "/home/antigravity",
                "sender_name": "PurpleCanyon",
                "to": ["RoseStone@Primus"],
                "subject": "Atomic claim",
                "body_md": "One delivery.",
            },
        )
        identities = await client.call_tool(
            "list_identities", {"project_key": "/home/antigravity", "include_remote": True}
        )
        assert identities.data["remote"] == []
        first = asyncio.create_task(app_module._flush_bridge_deliveries_once(limit=1))
        await asyncio.wait_for(started.wait(), timeout=3)
        second = await app_module._flush_bridge_deliveries_once(limit=1)
        release.set()
        result = await first
    assert len(calls) == 1
    assert second["processed"] == 0
    assert result["delivered"] == 1


@pytest.mark.asyncio
async def test_outbound_flush_blocks_missing_peer_token(isolated_env, monkeypatch):
    configure(monkeypatch)
    server = build_mcp_server()
    calls = []

    async def should_not_send(**kwargs):
        calls.append(kwargs)
        return {"id": 999}

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", should_not_send)
    async with Client(server) as client:
        await setup(client)
        await client.call_tool(
            "send_message",
            {
                "project_key": "/home/antigravity",
                "sender_name": "PurpleCanyon",
                "to": ["RoseStone@Primus"],
                "subject": "No unauthenticated attempt",
                "body_md": "A tokenless route must stop locally.",
            },
        )
        for name in (
            "AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS",
            "ANTIGRAVITY_AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS",
            "AGENT_MAIL_BRIDGE_PEER_TOKEN",
            "ANTIGRAVITY_AGENT_MAIL_BRIDGE_PEER_TOKEN",
        ):
            monkeypatch.delenv(name, raising=False)
        result = await app_module._flush_bridge_deliveries_once(limit=1)
        unchanged = await app_module._flush_bridge_deliveries_once(limit=1)
        assert calls == []
        monkeypatch.setenv("AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS", TOKEN)
        recovered = await app_module._flush_bridge_deliveries_once(limit=1)

    assert result["blocked"] == 1
    assert result["blocked_total"] == 1
    assert result["delivered"] == 0
    assert unchanged["processed"] == 0
    assert unchanged["blocked_total"] == 1
    assert recovered["delivered"] == 1
    assert recovered["blocked_total"] == 0
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_flush_uses_one_verified_peer_token_per_attempt(isolated_env, monkeypatch):
    configure(monkeypatch)
    server = build_mcp_server()
    lookup = app_module._bridge_outbound_peer_token
    reads = []
    sent_tokens = []

    def read_token(host):
        reads.append(host)
        return lookup(host)

    async def recovering_peer(*, arguments, **kwargs):
        sent_tokens.append(arguments["peer_token"])
        if len(sent_tokens) == 1:
            raise ConnectionError("peer is restarting")
        return {"id": 731}

    async with Client(server) as client:
        await setup(client)
        await client.call_tool("send_message", {
            "project_key": "/home/antigravity", "sender_name": "PurpleCanyon",
            "to": ["RoseStone@Primus"], "subject": "Rotation", "body_md": "Retry after rotation.",
        })
        monkeypatch.setattr(app_module, "_bridge_outbound_peer_token", read_token)
        monkeypatch.setattr(app_module, "_call_bridge_peer_tool", recovering_peer)
        first = await app_module._flush_bridge_deliveries_once(limit=1)
        assert first["retry"] == 1

        replacement = "replacement-" + TOKEN
        monkeypatch.setenv("AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS", replacement)
        await client.call_tool("upsert_bridge_peer", {
            "host_key": "Primus", "api_url": "http://127.0.0.1:18766/api/",
            "project_key": "/home/antigravity", "auth_token": replacement, "bridge_protocol_version": 1,
        })
        second = await app_module._flush_bridge_deliveries_once(limit=1)
        assert second["delivered"] == 1
        assert first["results"][0]["bridge_id"] == second["results"][0]["bridge_id"]
    assert reads == ["Primus", "Primus"]
    assert sent_tokens == [TOKEN, replacement]


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_receipt", [
    {}, {"id": True}, {"id": {"id": 42}}, {"id": []}, {"id": "   "}, {"id": -1},
    {"id": 42, "duplicate": "false"},
])
async def test_unreachable_peer_retries_same_delivery_then_recovers(isolated_env, monkeypatch, bad_receipt):
    configure(monkeypatch)
    server = build_mcp_server()
    calls = []
    outcomes = [ConnectionError("peer tunnel unavailable"), bad_receipt, {"id": 512}]

    async def flaky_peer(**kwargs):
        calls.append(kwargs)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", flaky_peer)
    async with Client(server) as client:
        await setup(client)
        sent = await client.call_tool(
            "send_message",
            {
                "project_key": "/home/antigravity",
                "sender_name": "PurpleCanyon",
                "to": ["RoseStone@Primus"],
                "subject": "Recovery",
                "body_md": "Retry the same durable delivery.",
            },
        )
        delivery_id = sent.data["bridge_deliveries"][0]["bridge_id"]
        first = await app_module._flush_bridge_deliveries_once(limit=1, max_attempts=3)
        false_success = await app_module._flush_bridge_deliveries_once(limit=1, max_attempts=3)
        recovered = await app_module._flush_bridge_deliveries_once(limit=1, max_attempts=3)

    assert first["retry"] == 1
    assert "peer tunnel unavailable" in first["results"][0]["last_error"]
    assert false_success["retry"] == 1
    assert recovered["delivered"] == 1
    assert len(calls) == 3
    assert {call["arguments"]["bridge_id"] for call in calls} == {delivery_id}
    assert len({call["arguments"]["bridge_dedupe_id"] for call in calls}) == 1


@pytest.mark.asyncio
async def test_live_peer_http_recovery_marks_durable_delivery_complete(isolated_env, monkeypatch):
    configure(monkeypatch)
    server = build_mcp_server()
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    listener.setblocking(False)
    api_url = f"http://127.0.0.1:{port}/api/"
    startup_complete = asyncio.Event()
    received = []
    peer_ready = asyncio.Event()

    @asynccontextmanager
    async def lifespan(_app):
        startup_complete.set()
        yield

    peer_app = FastAPI(lifespan=lifespan)

    @peer_app.get("/health/readiness")
    async def readiness():
        return {"status": "ready" if peer_ready.is_set() else "starting"}

    @peer_app.post("/api/")
    async def receive_bridge_call(request: Request):
        payload = await request.json()
        received.append(payload)
        return {
            "jsonrpc": "2.0",
            "id": payload["id"],
            "result": {"structuredContent": {"result": {"id": "primus-live-901"}}},
        }

    live_server = uvicorn.Server(
        uvicorn.Config(
            peer_app,
            host="127.0.0.1",
            port=port,
            log_level="critical",
            access_log=False,
            ws="none",
        )
    )
    serve_task = None
    try:
        async with Client(server) as client:
            await setup(client)
            await client.call_tool(
                "upsert_bridge_peer",
                {
                    "host_key": "Primus",
                    "api_url": api_url,
                    "project_key": "/home/antigravity",
                    "auth_token": TOKEN,
                    "bridge_protocol_version": 1,
                },
            )
            sent = await client.call_tool(
                "send_message",
                {
                    "project_key": "/home/antigravity",
                    "sender_name": "PurpleCanyon",
                    "to": ["RoseStone@Primus"],
                    "subject": "Live HTTP recovery",
                    "body_md": "Deliver through the restored loopback peer listener.",
                },
            )
            delivery_id = sent.data["bridge_deliveries"][0]["bridge_id"]

            # The port is reserved but not listening: the production HTTP client
            # must record the connection refusal as a retry, not a delivery.
            failed = await app_module._flush_bridge_deliveries_once(limit=1, max_attempts=2)
            assert failed["retry"] == 1
            assert failed["delivered"] == 0
            assert "connection" in failed["results"][0]["last_error"].casefold()

            parked = await app_module._flush_bridge_deliveries_once(limit=1, max_attempts=2)
            assert parked["waiting_for_peer"] == 1
            assert parked["results"][0]["attempts"] == 2
            offline = await app_module._flush_bridge_deliveries_once(limit=1, max_attempts=2)
            assert offline["processed"] == 0

            listener.listen(16)
            serve_task = asyncio.create_task(live_server.serve(sockets=[listener]))
            await asyncio.wait_for(startup_complete.wait(), timeout=5)

            starting = await app_module._flush_bridge_deliveries_once(limit=1, max_attempts=2)
            assert starting["processed"] == 0
            assert not received
            peer_ready.set()
            recovered = await app_module._flush_bridge_deliveries_once(limit=1, max_attempts=2)
            assert recovered["delivered"] == 1
            assert recovered["results"][0]["attempts"] == 3
            assert recovered["results"][0]["transport_state"] == "delivered"
            assert recovered["results"][0]["remote_message_id"] == "primus-live-901"

            assert len(received) == 1
            call = received[0]
            assert call["method"] == "tools/call"
            assert call["params"]["name"] == "bridge_receive_message"
            assert call["params"]["arguments"]["bridge_id"] == delivery_id
            assert call["params"]["arguments"]["peer_token"] == TOKEN
    finally:
        live_server.should_exit = True
        if serve_task is not None:
            try:
                await asyncio.wait_for(serve_task, timeout=5)
            except asyncio.TimeoutError:
                live_server.force_exit = True
                serve_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await serve_task
        else:
            listener.close()
        with contextlib.suppress(OSError):
            listener.close()


@pytest.mark.asyncio
async def test_contact_approval_failure_is_durable_without_creating_link(isolated_env, monkeypatch):
    configure(monkeypatch)
    server = build_mcp_server()
    async with Client(server) as registrar:
        requester_token = await setup(registrar)
        await registrar.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "codex-cli",
                "model": "local-test",
                "name": "TealEagle",
            },
        )
    async with Client(server) as client:
        with pytest.raises(ToolError):
            await client.call_tool(
                "macro_contact_handshake",
                {
                    "project_key": "/home/antigravity",
                    "requester": "PurpleCanyon",
                    "target": "TealEagle",
                    "auto_accept": True,
                    "requester_registration_token": requester_token,
                },
            )
        events = await client.call_tool(
            "list_agent_mail_operational_events",
            {"project_key": "/home/antigravity", "event_kind": "contact_handshake", "status": "active"},
        )
        from sqlalchemy import select

        async with app_module.get_session() as session:
            links = await session.execute(select(app_module.AgentLink))
            assert links.scalars().all() == []
    rows = tool_rows(events)
    assert len(rows) == 1
    assert rows[0]["target_agent"] == "TealEagle"


@pytest.mark.asyncio
async def test_contact_handshake_reports_target_approval_result(isolated_env, monkeypatch):
    configure(monkeypatch)
    server = build_mcp_server()
    async with Client(server) as registrar:
        requester_token = await setup(registrar)
        target_result = await registrar.call_tool(
            "register_agent",
            {
                "project_key": "/home/antigravity",
                "program": "codex-cli",
                "model": "local-test",
                "name": "TealEagle",
            },
        )

    async with Client(server) as client:
        result = await client.call_tool(
            "macro_contact_handshake",
            {
                "project_key": "/home/antigravity",
                "requester": "PurpleCanyon",
                "target": "TealEagle",
                "to_project": "/home/antigravity",
                "auto_accept": True,
                "requester_registration_token": requester_token,
                "target_registration_token": target_result.data["registration_token"],
            },
        )

    assert result.data["status"] == "approved"
    assert result.data["response"]["approved"] is True


@pytest.mark.asyncio
async def test_watchdog_share_skips_both_memory_mirror_entrypoints(monkeypatch):
    from types import SimpleNamespace

    def unexpected_call(*args, **kwargs):
        pytest.fail("Watchdog notice scheduled a Memory Fabric write")

    monkeypatch.setattr(asyncio, "create_task", unexpected_call)
    monkeypatch.setattr(asyncio, "to_thread", unexpected_call)
    settings = SimpleNamespace(memory_fabric_mirror_enabled=True)
    payload = {"subject": "Primus core service outage: Memory Fabric tunnel"}
    args = (settings, None, None, [], payload, "<!-- ag-share-id: 42 -->")
    app_module._schedule_memory_fabric_mail_mirror(*args)
    await app_module._mirror_message_to_memory_fabric(*args)
    assert not app_module._is_machine_coordination_notice(payload, "Ordinary operator mail")
    assert not app_module._is_machine_coordination_notice(
        {"subject": "Repair request"}, "ag-share-id: 43\nagent-mail-control: executable=true"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value", "expected_error"),
    [
        ("dest_project_key", " ", "BRIDGE_PEER_PROJECT_REQUIRED"),
        ("dest_project_key", "/home/Antigravity", "BRIDGE_PEER_PROJECT_MISMATCH"),
        ("source_project_key", "", "BRIDGE_LOCAL_PROJECT_REQUIRED"),
        ("source_agent", "SwiftCat", "BRIDGE_RETIRED_IDENTITY"),
        ("source_agent", "RoseStone", "BRIDGE_LOCAL_OWNER_MISMATCH"),
        ("source_host", "Primus", "BRIDGE_SOURCE_HOST_MISMATCH"),
        ("dest_agent", "SwiftCat", "BRIDGE_RETIRED_IDENTITY"),
    ],
)
async def test_flush_revalidates_queued_route(isolated_env, monkeypatch, field, value, expected_error):
    configure(monkeypatch)
    calls = []

    async def peer(**kwargs):
        calls.append(kwargs)
        return {"id": 512}

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", peer)
    async with Client(build_mcp_server()) as client:
        await setup(client)
        sent = await client.call_tool(
            "send_message",
            {"project_key": "/home/antigravity", "sender_name": "PurpleCanyon",
             "to": ["RoseStone@Primus"], "subject": "Queue validation", "body_md": "Check stored route."},
        )
        row_id = sent.data["bridge_deliveries"][0]["id"]
        async with app_module.get_session() as session:
            row = await session.get(app_module.AgentMailBridgeDelivery, row_id)
            setattr(row, field, value)
            await session.commit()
        summary = await app_module._flush_bridge_deliveries_once(limit=1)
        assert summary["blocked"] == 1
        assert calls == []
        async with app_module.get_session() as session:
            row = await session.get(app_module.AgentMailBridgeDelivery, row_id)
            assert row.status == "blocked"
            assert expected_error in row.last_error
            assert getattr(row, field) == value


@pytest.mark.asyncio
async def test_approved_contact_cannot_clear_failed_welcome(isolated_env, monkeypatch):
    configure(monkeypatch)
    server = build_mcp_server()
    project = "/home/antigravity"
    async with Client(server) as registrar:
        requester = await setup(registrar)
        target = await registrar.call_tool(
            "register_agent",
            {"project_key": project, "program": "workx", "model": "local-test", "name": "RoseStone"},
        )
    policy = {
        "project_key": project, "agent_name": "RoseStone",
        "registration_token": target.data["registration_token"],
    }
    args = {
        "project_key": project, "requester": "PurpleCanyon", "target": "RoseStone",
        "auto_accept": True, "requester_registration_token": requester,
        "target_registration_token": target.data["registration_token"],
    }
    welcome = {"welcome_subject": "Welcome", "welcome_body": "Contact is ready."}
    events_query = {"project_key": project, "event_kind": "contact_welcome", "status": "active"}
    async with Client(server) as client:
        await client.call_tool("set_contact_policy", {**policy, "policy": "block_all"})
        failed = (await client.call_tool("macro_contact_handshake", {**args, **welcome})).data
        assert failed["contact_status"] == "approved"
        assert failed["status"] == "partial_failure"
        assert failed["welcome_message"] is None
        event = failed["alerts"][0]
        assert event["code"] == "WELCOME_MESSAGE_FAILED" and event["status"] == "active"

        await client.call_tool("macro_contact_handshake", args)
        await client.call_tool("set_contact_policy", {**policy, "policy": "open"})
        other = await client.call_tool("macro_contact_handshake", {**args, **welcome, "thread_id": "other"})
        assert other.data["status"] == "approved", other.data
        active = tool_rows(await client.call_tool("list_agent_mail_operational_events", events_query))
        assert [row["id"] for row in active] == [event["id"]]

        recovered = (await client.call_tool("macro_contact_handshake", {**args, **welcome})).data
        assert recovered["status"] == "approved", recovered
        assert recovered["alerts"] == []
        assert recovered["welcome_message"]["deliveries"][0]["payload"]["id"] > 0
        assert tool_rows(await client.call_tool("list_agent_mail_operational_events", events_query)) == []
        resolved = tool_rows(await client.call_tool(
            "list_agent_mail_operational_events", {**events_query, "status": "resolved"},
        ))
        assert [row["id"] for row in resolved] == [event["id"]]


@pytest.mark.asyncio
async def test_real_signal_write_failure_keeps_mail_and_allows_immediate_recovery(isolated_env, monkeypatch, tmp_path):
    configure(monkeypatch)
    signals = tmp_path / "signals"
    signals.write_text("not a directory")
    monkeypatch.setenv("NOTIFICATIONS_ENABLED", "true")
    monkeypatch.setenv("NOTIFICATIONS_SIGNALS_DIR", str(signals))
    monkeypatch.setenv("NOTIFICATIONS_DEBOUNCE_MS", "60000")
    project = "/home/antigravity"
    async with Client(build_mcp_server()) as client:
        token = await setup(client)
        bridge = (await client.call_tool("bridge_receive_message", receive_args())).data
        assert bridge["notification_state"] == "failed"
        assert bridge["alerts"][0]["code"] == "BRIDGE_NOTIFICATION_NOT_CONFIRMED"
        await client.call_tool("set_contact_policy", {
            "project_key": project, "agent_name": "PurpleCanyon", "policy": "open", "registration_token": token,
        })
        send = {
            "project_key": project, "sender_name": "PurpleCanyon", "sender_token": token,
            "to": ["PurpleCanyon"], "subject": "Local signal check", "body_md": "Durable test mail",
        }
        local = (await client.call_tool("send_message", send)).data["deliveries"][0]["payload"]
        assert local["notification_state"] == "failed"
        assert local["alerts"][0]["code"] == "NOTIFICATION_NOT_CONFIRMED"
        failures = tool_rows(await client.call_tool("list_agent_mail_operational_events", {
            "project_key": project, "event_kind": "notification", "status": "active",
        }))
        assert {row["message_id"] for row in failures} == {bridge["id"], local["id"]}
        async with app_module.get_session() as session:
            for message_id in (bridge["id"], local["id"]):
                stored = await session.get(app_module.Message, message_id)
                assert stored.notification_state == "failed" and stored.body_md

        signals.unlink()
        delivered = (await client.call_tool("send_message", send)).data["deliveries"][0]["payload"]
        assert delivered["notification_state"] == "delivered"
        [signal] = list(signals.rglob("PurpleCanyon.signal"))
        coalesced = (await client.call_tool("send_message", send)).data["deliveries"][0]["payload"]
        assert coalesced["notification_state"] == "coalesced"
        signal.unlink()
        fresh = (await client.call_tool("send_message", send)).data["deliveries"][0]["payload"]
        assert fresh["notification_state"] == "delivered" and signal.is_file()


@pytest.mark.asyncio
@pytest.mark.parametrize("late_failure", [True, False])
async def test_late_flush_cannot_replace_recovered_receipt(isolated_env, monkeypatch, late_failure):
    from datetime import timedelta

    configure(monkeypatch)
    started, release = asyncio.Event(), asyncio.Event()

    async def peer(**kwargs):
        if started.is_set():
            return {"id": "current-receipt"}
        started.set()
        await release.wait()
        if late_failure:
            raise ConnectionError("old connection closed")
        return {"id": "late-receipt"}

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", peer)
    async with Client(build_mcp_server()) as client:
        await setup(client)
        sent = await client.call_tool("send_message", {
            "project_key": "/home/antigravity", "sender_name": "PurpleCanyon",
            "to": ["RoseStone@Primus"], "subject": "claim recovery", "body_md": "one durable receipt",
        })
        row_id = sent.data["bridge_deliveries"][0]["id"]
        old = asyncio.create_task(app_module._flush_bridge_deliveries_once(limit=1))
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            async with app_module.get_session() as session:
                row = await session.get(app_module.AgentMailBridgeDelivery, row_id)
                row.updated_ts = app_module._naive_utc() - timedelta(hours=1)
                await session.commit()
            recovered = await app_module._flush_bridge_deliveries_once(limit=1)
            assert recovered["delivered"] == 1
        finally:
            release.set()
            late = await old

        async with app_module.get_session() as session:
            row = await session.get(app_module.AgentMailBridgeDelivery, row_id)
            assert (row.status, row.remote_message_id, row.attempts) == ("delivered", "current-receipt", 2)
            assert row.last_error == ""
        assert late["results"][0]["transport_state"] == "superseded"
        assert late["delivered"] == late["failed"] == late["retry"] == 0


def test_legacy_rosestone_envelope_has_only_one_direction():
    from mcp_agent_mail.bridge_identity import BridgeIdentityError, configured_contract, resolve_message_provenance

    with pytest.raises(BridgeIdentityError, match="authenticated Primus"):
        resolve_message_provenance(
            source_agent="TealCove", source_host="Datacube", body_md=BODY,
            transport_mailbox=None, contract=configured_contract("Primus"),
        )


@pytest.mark.asyncio
async def test_eligible_delivery_behind_unchanged_blocked_rows(isolated_env, monkeypatch):
    configure(monkeypatch)
    calls = []

    async def peer(**kwargs):
        calls.append(kwargs["arguments"]["subject"])
        return {"id": 901}

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", peer)
    async with Client(build_mcp_server()) as client:
        await setup(client)
        ids = []
        for index in range(6):
            sent = await client.call_tool("send_message", {
                "project_key": "/home/antigravity", "sender_name": "PurpleCanyon",
                "to": ["RoseStone@Primus"], "subject": f"job-{index}", "body_md": "test",
            })
            ids.append(sent.data["bridge_deliveries"][0]["id"])
        async with app_module.get_session() as session:
            for row_id in ids[:-1]:
                row = await session.get(app_module.AgentMailBridgeDelivery, row_id)
                row.dest_host = "retired-route"
                row.status = "blocked"
                row.last_error = "bridge peer is not configured or disabled"
            await session.commit()
        result = await app_module._flush_bridge_deliveries_once(limit=1)
        assert result["delivered"] == 1 and calls == ["job-5"]
        async with app_module.get_session() as session:
            for row_id in ids[:-1]:
                row = await session.get(app_module.AgentMailBridgeDelivery, row_id)
                assert row.status == "blocked" and row.attempts == 0


@pytest.mark.asyncio
async def test_direct_contact_request_keeps_identity_roster_fixed(isolated_env, monkeypatch):
    from sqlalchemy import select

    configure(monkeypatch)
    async with Client(build_mcp_server()) as client:
        token = await setup(client)
        request = {
            "project_key": "/home/antigravity", "from_agent": "PurpleCanyon", "to_agent": "RedLake",
            "registration_token": token, "register_if_missing": True,
        }
        with pytest.raises(ToolError, match="cannot create an Agent Mail identity"):
            await client.call_tool("request_contact", request)
        async with app_module.get_session() as session:
            assert (await session.execute(select(app_module.Agent.name))).scalars().all() == ["PurpleCanyon"]
            assert (await session.execute(select(app_module.AgentLink.id))).scalars().all() == []


@pytest.mark.asyncio
async def test_concurrent_operational_failures_keep_every_occurrence(isolated_env):
    scope = {
        "event_kind": "contact_welcome", "project_key": "/home/antigravity",
        "actor_agent": "PurpleCanyon", "target_agent": "RoseStone", "correlation_id": "welcome",
    }

    async def record():
        return await app_module._record_operational_event(
            **scope, code="WELCOME_MESSAGE_FAILED", error_type="ConnectionError",
        )

    first_reports = await asyncio.gather(*(record() for _ in range(4)))
    resolutions = await asyncio.gather(*(app_module._resolve_operational_events(**scope) for _ in range(4)))
    assert sorted(resolutions) == [0, 0, 0, 1]
    next_reports = await asyncio.gather(*(record() for _ in range(12)))
    reports = first_reports + next_reports
    event_id = reports[0]["id"]
    assert {r["id"] for r in reports} == {event_id}
    async with app_module.get_session() as session:
        event = await session.get(app_module.AgentMailOperationalEvent, event_id)
        assert event.occurrences == len(reports)
        assert event.status == "active"
        assert event.resolved_ts is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("overrides", "code"), [
    ({"project_key": " "}, "BRIDGE_LOCAL_PROJECT_REQUIRED"),
    ({"to": []}, "BRIDGE_RECIPIENT_REQUIRED"),
    ({"source_agent": ""}, "BRIDGE_SOURCE_IDENTITY_REQUIRED"),
])
async def test_intake_validation_failure_is_visible(isolated_env, monkeypatch, overrides, code):
    from sqlalchemy import select

    configure(monkeypatch)
    async with Client(build_mcp_server()) as client:
        await setup(client)
        for _ in range(2):
            with pytest.raises(ToolError):
                await client.call_tool("bridge_receive_message", receive_args(**overrides))
        alerts = await client.call_tool("list_agent_mail_operational_events", {
            "project_key": "/home/antigravity", "event_kind": "bridge_receive", "status": "active",
        })
        identities = await client.call_tool("list_identities", {
            "project_key": "/home/antigravity", "include_remote": True,
        })
        async with app_module.get_session() as session:
            assert (await session.execute(select(app_module.Message.id))).first() is None
    rows = tool_rows(alerts)
    assert [(row["code"], row["occurrences"]) for row in rows] == [(code, 2)]
    assert rows[0]["actor_agent"] == ""
    assert identities.data["remote"] == []


@pytest.mark.parametrize("sse", [False, True])
@pytest.mark.parametrize("entrypoint", ["server", "cli"])
def test_peer_mcp_tool_failure_never_returns_content(sse, entrypoint):
    from mcp_agent_mail.cli import _parse_bridge_mcp_response

    parse = app_module._parse_mcp_tool_payload if entrypoint == "server" else _parse_bridge_mcp_response

    def envelope(result):
        message = json.dumps({"jsonrpc": "2.0", "id": 1, "result": result})
        return f"event: message\ndata: {message}\n\n" if sse else message

    diagnostic = "Private request details"
    failure = {"isError": True, "content": [{"type": "text", "text": diagnostic}]}
    with pytest.raises(RuntimeError, match="Peer MCP tool reported failure") as exc:
        parse(envelope(failure))
    assert diagnostic not in str(exc.value)
    receipt = {"id": 9}
    for flag in ({}, {"isError": False}):
        assert parse(envelope({**flag, "structuredContent": receipt})) == receipt


@pytest.mark.asyncio
@pytest.mark.parametrize("committed", [False, True], ids=["before-commit", "after-commit"])
async def test_contact_intro_retry_preserves_receipt_and_failure(isolated_env, monkeypatch, committed):
    configure(monkeypatch)
    project = "/home/antigravity"
    server = build_mcp_server()
    async with Client(server) as client:
        requester = await setup(client)
        await client.call_tool("register_agent", {
            "project_key": project, "name": "RoseStone", "program": "workx", "model": "local-test",
        })
        request = {
            "project_key": project, "from_agent": "PurpleCanyon", "to_agent": "RoseStone",
            "registration_token": requester, "reason": "Confirm directed contact.",
        }
        original = app_module._create_message

        async def interrupted(*args, **kwargs):
            if committed:
                await original(*args, **kwargs)
            raise OSError("private contact storage fault")

        with monkeypatch.context() as patch:
            patch.setattr(app_module, "_create_message", interrupted)
            with pytest.raises(ToolError, match="Contact introduction did not finish"):
                await client.call_tool("request_contact", request)
        query = {"project_key": project, "event_kind": "contact_intro", "status": "active"}
        events = tool_rows(await client.call_tool("list_agent_mail_operational_events", query))
        assert len(events) == 1 and events[0]["code"] == "CONTACT_INTRO_FAILED"
        assert bool(events[0]["message_id"]) == committed
        retry = {**request, "reason": ""}
        first, second = await asyncio.gather(
            client.call_tool("request_contact", retry), client.call_tool("request_contact", retry),
        )
        assert first.data["status"] == second.data["status"] == "pending"
        assert first.data["intro_delivery_state"] == second.data["intro_delivery_state"] == "stored"
        assert first.data["intro_message_id"] == second.data["intro_message_id"]
        assert first.data["intro_message_id"] > 0
        async with app_module.get_session() as session:
            messages = (await session.execute(app_module.select(app_module.Message).where(
                app_module.Message.subject == "Contact request from PurpleCanyon"
            ))).scalars().all()
            assert len(messages) == 1 and messages[0].id == first.data["intro_message_id"]
            assert messages[0].body_md == request["reason"]
        for result in (first, second):
            alerts = result.data["alerts"]
            assert [e["id"] for e in alerts] == ([events[0]["id"]] if committed else [])
        active = tool_rows(await client.call_tool("list_agent_mail_operational_events", query))
        assert bool(active) == committed


@pytest.mark.asyncio
async def test_historical_pending_contact_does_not_send_another_intro(isolated_env, monkeypatch):
    configure(monkeypatch)
    async with Client(build_mcp_server()) as client:
        project = "/home/antigravity"
        requester = await setup(client)
        await client.call_tool("register_agent", {
            "project_key": project, "name": "RoseStone", "program": "workx", "model": "local-test",
        })
        request = {
            "project_key": project, "from_agent": "PurpleCanyon", "to_agent": "RoseStone",
            "registration_token": requester,
        }
        first = (await client.call_tool("request_contact", request)).data
        assert first["intro_delivery_state"] == "stored"
        async with app_module.get_session() as session:
            link = (await session.execute(app_module.select(app_module.AgentLink))).scalar_one()
            link.intro_request_key = None
            link.intro_message_id = None
            await session.commit()
        again = (await client.call_tool("request_contact", request)).data
        assert again["status"] == "pending" and again["intro_delivery_state"] == "unverified"
        assert again["intro_message_id"] is None
        async with app_module.get_session() as session:
            assert (await session.execute(app_module.select(app_module.Message.id))).scalar_one() == first["intro_message_id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("cross_project", [False, True])
async def test_auto_approval_requires_explicit_target_token_even_when_session_bound(isolated_env, monkeypatch, cross_project):
    configure(monkeypatch)
    server = build_mcp_server()
    async with Client(server) as client:
        requester_token = await setup(client)
        target_project = "/target-project" if cross_project else "/home/antigravity"
        if cross_project:
            await client.call_tool("ensure_project", {"human_key": target_project})
        target = await client.call_tool(
            "register_agent",
            {"project_key": target_project, "program": "workx", "model": "local-test", "name": "TealEagle"},
        )
        args = {
            "project_key": "/home/antigravity",
            "requester": "PurpleCanyon",
            "target": "TealEagle",
            "auto_accept": True,
            "requester_registration_token": requester_token,
        }
        if cross_project:
            args["to_project"] = target_project
        for token in (None, "", "incorrect-token"):
            with pytest.raises(ToolError, match="target_registration_token"):
                await client.call_tool("macro_contact_handshake", {**args, "target_registration_token": token})
        async with app_module.get_session() as session:
            links = (await session.execute(app_module.select(app_module.AgentLink))).scalars().all()
            assert links == []
        events = tool_rows(await client.call_tool(
            "list_agent_mail_operational_events",
            {"project_key": "/home/antigravity", "event_kind": "contact_handshake", "status": "active"},
        ))
        assert events and events[0]["target_agent"] == "TealEagle"
        approved = await client.call_tool(
            "macro_contact_handshake", {**args, "target_registration_token": target.data["registration_token"]}
        )
        assert approved.data["status"] == "approved"


@pytest.mark.asyncio
async def test_existing_repairman_can_exchange_local_mail_without_becoming_bridge_owner(isolated_env, monkeypatch):
    configure(monkeypatch)
    server = build_mcp_server()
    async with Client(server) as client:
        owner_token = await setup(client)
        project = await app_module._get_project_by_identifier("/home/antigravity")
        async with app_module.get_session() as session:
            session.add(app_module.Agent(
                project_id=project.id,
                name="mister-fixit",
                program="repairman",
                model="local-test",
                contact_policy="open",
                registration_token="existing-repairman-token",
            ))
            await session.commit()
        await client.call_tool("set_contact_policy", {
            "project_key": project.human_key, "agent_name": "PurpleCanyon", "policy": "open",
            "registration_token": owner_token,
        })
        local = await client.call_tool("send_message", {
            "project_key": project.human_key, "sender_name": "PurpleCanyon", "sender_token": owner_token,
            "to": ["mister-fixit"], "subject": "Repair request", "body_md": "Local repairman test.",
        })
        assert local.data["count"] == 1
        reply = await client.call_tool("send_message", {
            "project_key": project.human_key, "sender_name": "mister-fixit",
            "sender_token": "existing-repairman-token", "to": ["PurpleCanyon"],
            "subject": "Repair result", "body_md": "Local repairman reply.",
        })
        assert reply.data["count"] == 1
        with pytest.raises(app_module.BridgeIdentityError, match="Local bridge owner"):
            app_module.validate_local_owner("mister-fixit", app_module.configured_contract())


@pytest.mark.asyncio
async def test_remote_notification_failures_are_durable_and_separate_from_delivery(isolated_env, monkeypatch):
    configure(monkeypatch)
    responses = iter((
        {"id": 101, "notification_state": "failed"},
        {"id": 102, "notification_state": "delivered"},
        {"id": 103},
        {"id": 104, "notification_state": {"status": "failed"}},
    ))

    async def peer_response(**_kwargs):
        return next(responses)

    monkeypatch.setattr(app_module, "_call_bridge_peer_tool", peer_response)
    async with Client(build_mcp_server()) as client:
        await setup(client)
        for index, expected_state, expected_unconfirmed in (
            (1, "failed", 1), (2, "delivered", 1), (3, "unknown", 2), (4, "unknown", 3),
        ):
            sent = await client.call_tool("send_message", {
                "project_key": "/home/antigravity", "sender_name": "PurpleCanyon",
                "to": ["RoseStone@Primus"], "subject": f"Notification {index}",
                "body_md": f"Durable delivery {index}",
            })
            bridge_id = sent.data["bridge_deliveries"][0]["bridge_id"]
            result = await app_module._flush_bridge_deliveries_once(dest_host="Primus", limit=1)
            assert result["delivered"] == 1
            assert result["remote_notification_unconfirmed_total"] == expected_unconfirmed
            row = result["results"][0]
            assert row["bridge_id"] == bridge_id
            assert row["remote_notification_state"] == expected_state
            async with app_module.get_session() as session:
                stored = (await session.execute(app_module.select(app_module.AgentMailBridgeDelivery).where(
                    app_module.AgentMailBridgeDelivery.bridge_id == bridge_id
                ))).scalar_one()
                assert stored.status == "delivered"
                assert stored.remote_notification_state == expected_state


@pytest.mark.asyncio
async def test_bound_session_does_not_bypass_an_explicit_empty_token(isolated_env, monkeypatch):
    configure(monkeypatch)
    async with Client(build_mcp_server()) as client:
        token = await setup(client)
        args = {"project_key": "/home/antigravity", "agent_name": "PurpleCanyon", "policy": "open"}
        with pytest.raises(ToolError, match="registration_token"):
            await client.call_tool("set_contact_policy", {**args, "registration_token": ""})
        result = await client.call_tool("set_contact_policy", {**args, "registration_token": token})
        assert result.data["policy"] == "open"
