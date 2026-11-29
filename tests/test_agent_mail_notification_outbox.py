from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest
from fastmcp import Client
from sqlalchemy import select

import mcp_agent_mail.app as app_module
from mcp_agent_mail.config import clear_settings_cache
from mcp_agent_mail.db import get_session
from mcp_agent_mail.models import AgentMailNotificationOutbox


def _rows(result):
    data = result.data
    if isinstance(data, list):
        return [getattr(item, "root", item) for item in data]
    root = getattr(data, "root", None)
    if isinstance(root, list):
        return [getattr(item, "root", item) for item in root]
    return []


async def _register_open_recipient(client, project_key):
    await client.call_tool(
        "register_agent",
        {"project_key": project_key, "program": "test", "model": "local-test", "name": "BlueLake"},
    )
    recipient = await client.call_tool(
        "register_agent",
        {"project_key": project_key, "program": "test", "model": "local-test", "name": "GreenCastle"},
    )
    await client.call_tool(
        "set_contact_policy",
        {
            "project_key": project_key,
            "agent_name": "GreenCastle",
            "policy": "open",
            "registration_token": recipient.data["registration_token"],
        },
    )


@pytest.mark.asyncio
async def test_notification_failure_is_durable_visible_and_claimed_once(isolated_env, monkeypatch, tmp_path):
    monkeypatch.setenv("NOTIFICATIONS_ENABLED", "true")
    monkeypatch.setenv("NOTIFICATIONS_SIGNALS_DIR", str(tmp_path / "signals"))
    monkeypatch.setenv("NOTIFICATIONS_DEBOUNCE_MS", "0")
    clear_settings_cache()

    async def fail_first_attempt(settings, project_slug, agent_name, message_metadata):
        raise OSError("simulated notification filesystem outage")

    monkeypatch.setattr(app_module, "emit_notification_signal", fail_first_attempt)
    server = app_module.build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/agent-mail-notification-test"})
        await _register_open_recipient(client, "/agent-mail-notification-test")
        sent = await client.call_tool(
            "send_message",
            {
                "project_key": "/agent-mail-notification-test",
                "sender_name": "BlueLake",
                "to": ["GreenCastle"],
                "subject": "Notification retry proof",
                "body_md": "The message remains durable while notification delivery retries.",
            },
        )
        message_payload = sent.data["deliveries"][0]["payload"]
        message_id = message_payload["id"]
        first_result = message_payload["notification_delivery"]
        assert first_result["retry"] == 1
        assert first_result["results"][0]["last_error"] == "simulated notification filesystem outage"

        pending = await client.call_tool("list_notification_deliveries", {"status": "retry"})
        pending_rows = _rows(pending)
        assert len(pending_rows) == 1
        async with get_session() as session:
            row = (await session.execute(select(AgentMailNotificationOutbox))).scalars().one()
            assert row.message_id == message_id
            assert row.status == "retry"
            assert row.last_error == "simulated notification filesystem outage"

        entered = asyncio.Event()
        release = asyncio.Event()
        attempts = 0

        async def delayed_success(settings, project_slug, agent_name, message_metadata):
            nonlocal attempts
            attempts += 1
            entered.set()
            await release.wait()
            return True

        monkeypatch.setattr(app_module, "emit_notification_signal", delayed_success)
        first_flush = asyncio.create_task(app_module._flush_notification_outbox_once(message_id=message_id))
        await asyncio.wait_for(entered.wait(), timeout=5)
        overlapping_flush = await app_module._flush_notification_outbox_once(message_id=message_id)
        assert overlapping_flush["processed"] == 0
        release.set()
        recovered = await first_flush

        assert attempts == 1
        assert recovered["delivered"] == 1
        final_state = await client.call_tool("list_notification_deliveries", {"status": "delivered"})
        final_rows = _rows(final_state)
        assert len(final_rows) == 1

        async with get_session() as session:
            rows = await session.execute(select(AgentMailNotificationOutbox))
            final_row = rows.scalars().one()
            assert final_row.message_id == message_id
            assert final_row.status == "delivered"
            assert final_row.attempts == 2


@pytest.mark.asyncio
async def test_stale_notification_attempt_cannot_overwrite_newer_delivery(isolated_env, monkeypatch, tmp_path):
    monkeypatch.setenv("NOTIFICATIONS_ENABLED", "true")
    monkeypatch.setenv("NOTIFICATIONS_SIGNALS_DIR", str(tmp_path / "signals"))
    monkeypatch.setenv("NOTIFICATIONS_DEBOUNCE_MS", "0")
    clear_settings_cache()
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def emit_with_stale_failure(settings, project_slug, agent_name, message_metadata):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("initial notification failure")
        if calls == 2:
            entered.set()
            await release.wait()
            raise OSError("late result from superseded attempt")
        return True

    monkeypatch.setattr(app_module, "emit_notification_signal", emit_with_stale_failure)
    server = app_module.build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/agent-mail-notification-stale-test"})
        await _register_open_recipient(client, "/agent-mail-notification-stale-test")
        sent = await client.call_tool(
            "send_message",
            {
                "project_key": "/agent-mail-notification-stale-test",
                "sender_name": "BlueLake",
                "to": ["GreenCastle"],
                "subject": "Stale notification claim proof",
                "body_md": "A delayed old attempt must not overwrite a newer delivery.",
            },
        )
        message_id = sent.data["deliveries"][0]["payload"]["id"]
        first_flush = asyncio.create_task(app_module._flush_notification_outbox_once(message_id=message_id))
        await asyncio.wait_for(entered.wait(), timeout=5)

        async with get_session() as session:
            row = (await session.execute(select(AgentMailNotificationOutbox))).scalars().one()
            row.updated_ts = app_module._naive_utc() - timedelta(seconds=600)
            session.add(row)
            await session.commit()

        newer_flush = await app_module._flush_notification_outbox_once(message_id=message_id)
        assert newer_flush["delivered"] == 1
        release.set()
        older_flush = await first_flush
        assert older_flush["superseded"] == 1
        assert calls == 3

        async with get_session() as session:
            row = (await session.execute(select(AgentMailNotificationOutbox))).scalars().one()
            assert row.status == "delivered"
            assert row.attempts == 3


@pytest.mark.asyncio
async def test_disabled_notification_block_is_quiet_until_configuration_recovers(
    isolated_env, monkeypatch, tmp_path
):
    monkeypatch.setenv("NOTIFICATIONS_ENABLED", "true")
    monkeypatch.setenv("NOTIFICATIONS_SIGNALS_DIR", str(tmp_path / "signals"))
    monkeypatch.setenv("NOTIFICATIONS_DEBOUNCE_MS", "0")
    clear_settings_cache()

    async def fail_notification(settings, project_slug, agent_name, message_metadata):
        raise OSError("simulated notification write failure")

    monkeypatch.setattr(app_module, "emit_notification_signal", fail_notification)
    server = app_module.build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/agent-mail-notification-disabled"})
        await _register_open_recipient(client, "/agent-mail-notification-disabled")
        sent = await client.call_tool(
            "send_message",
            {
                "project_key": "/agent-mail-notification-disabled",
                "sender_name": "BlueLake",
                "to": ["GreenCastle"],
                "subject": "Notification remains queued",
                "body_md": "The notification is retained while disabled.",
            },
        )
        message_id = sent.data["deliveries"][0]["payload"]["id"]
        first = sent.data["deliveries"][0]["payload"]["notification_delivery"]
        assert first["retry"] == 1

        monkeypatch.setenv("NOTIFICATIONS_ENABLED", "false")
        clear_settings_cache()
        blocked = await app_module._flush_notification_outbox_once(message_id=message_id)
        assert blocked["blocked"] == 1

        async with get_session() as session:
            first_row = (await session.execute(select(AgentMailNotificationOutbox))).scalars().one()
            assert first_row.attempts == 2
            assert first_row.last_error == "notifications are disabled; enable them before retrying this record"

        repeated = await app_module._flush_notification_outbox_once(message_id=message_id)
        assert repeated["processed"] == 0
        async with get_session() as session:
            row = (await session.execute(select(AgentMailNotificationOutbox))).scalars().one()
            assert row.status == "blocked"
            assert row.attempts == 2

        async def recovered_signal(settings, project_slug, agent_name, message_metadata):
            return True

        monkeypatch.setenv("NOTIFICATIONS_ENABLED", "true")
        clear_settings_cache()
        monkeypatch.setattr(app_module, "emit_notification_signal", recovered_signal)
        recovered = await app_module._flush_notification_outbox_once(message_id=message_id)
        assert recovered["delivered"] == 1
        async with get_session() as session:
            row = (await session.execute(select(AgentMailNotificationOutbox))).scalars().one()
            assert row.status == "delivered"
            assert row.attempts == 3
