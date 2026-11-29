from __future__ import annotations

from datetime import timedelta

import pytest
from fastmcp import Client
from sqlalchemy import select

import mcp_agent_mail.app as app_module
from mcp_agent_mail.config import clear_settings_cache
from mcp_agent_mail.db import get_session
from mcp_agent_mail.models import AgentMailNotificationOutbox


def _payload(result):
    data = getattr(result, "data", None)
    if isinstance(data, dict):
        nested = data.get("result")
        return nested if isinstance(nested, dict) else data
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        nested = structured.get("result")
        return nested if isinstance(nested, dict) else structured
    raise AssertionError(f"expected structured tool payload, got {type(data).__name__}")


def test_delivery_alerts_classify_failures_without_payload_contents():
    alerts = app_module._delivery_pipeline_alerts(
        "bridge_delivery",
        [
            {"id": 11, "transport_state": "failed", "body_md": "must not be surfaced"},
            {"id": 12, "transport_state": "blocked"},
            {"id": 13, "transport_state": "retry"},
            {"id": 14, "transport_state": "delivered"},
        ],
        {"failed": 17},
    )

    by_code = {item["code"]: item for item in alerts}
    assert by_code["bridge_delivery_failed"]["severity"] == "critical"
    assert by_code["bridge_delivery_failed"]["count"] == 17
    assert by_code["bridge_delivery_failed"]["record_ids"] == [11]
    assert by_code["bridge_delivery_blocked"]["severity"] == "error"
    assert by_code["bridge_delivery_retry"]["severity"] == "warning"
    assert all("body_md" not in item for item in alerts)


@pytest.mark.asyncio
async def test_pipeline_status_surfaces_retry_and_terminal_failure_inline(
    isolated_env, monkeypatch, tmp_path
):
    monkeypatch.setenv("NOTIFICATIONS_ENABLED", "true")
    monkeypatch.setenv("NOTIFICATIONS_SIGNALS_DIR", str(tmp_path / "signals"))
    monkeypatch.setenv("NOTIFICATIONS_DEBOUNCE_MS", "0")
    clear_settings_cache()

    async def fail_notification(settings, project_slug, agent_name, message_metadata):
        raise OSError("simulated signal sink failure")

    monkeypatch.setattr(app_module, "emit_notification_signal", fail_notification)
    server = app_module.build_mcp_server()
    async with Client(server) as client:
        project_key = "/agent-mail-pipeline-alert-test"
        await client.call_tool("ensure_project", {"human_key": project_key})
        registrations = {}
        for name in ("BlueLake", "GreenCastle"):
            registrations[name] = await client.call_tool(
                "register_agent",
                {
                    "project_key": project_key,
                    "program": "test",
                    "model": "local-test",
                    "name": name,
                },
            )
        await client.call_tool(
            "set_contact_policy",
            {
                "project_key": project_key,
                "agent_name": "GreenCastle",
                "policy": "open",
                "registration_token": registrations["GreenCastle"].data["registration_token"],
            },
        )
        sent = await client.call_tool(
            "send_message",
            {
                "project_key": project_key,
                "sender_name": "BlueLake",
                "to": ["GreenCastle"],
                "subject": "Pipeline alert evidence",
                "body_md": "Message remains durable while its signal retries.",
            },
        )
        message_id = sent.data["deliveries"][0]["payload"]["id"]
        inline_delivery = sent.data["deliveries"][0]["payload"]["notification_delivery"]
        assert inline_delivery["alerts"][0]["code"] == "notification_delivery_retry"

        status_result = await client.call_tool("delivery_pipeline_status", {})
        status = _payload(status_result)
        assert status["status"] == "degraded"
        assert status["queues"]["notification"]["counts_by_status"]["retry"] == 1
        assert any(alert["code"] == "notification_retry" for alert in status["alerts"])

        async with get_session() as session:
            row = (
                await session.execute(
                    select(AgentMailNotificationOutbox).where(
                        AgentMailNotificationOutbox.message_id == message_id
                    )
                )
            ).scalars().one()
            row.status = "failed"
            row.last_error = "terminal test failure"
            session.add(row)
            await session.commit()

        failed_result = await client.call_tool("delivery_pipeline_status", {})
        failed = _payload(failed_result)
        assert failed["status"] == "critical"
        alert = next(item for item in failed["alerts"] if item["code"] == "notification_failed")
        assert alert["severity"] == "critical"
        assert alert["record_ids"] == [row.id]

        async with get_session() as session:
            row = (
                await session.execute(
                    select(AgentMailNotificationOutbox).where(
                        AgentMailNotificationOutbox.message_id == message_id
                    )
                )
            ).scalars().one()
            row.status = "sending"
            row.updated_ts = app_module._naive_utc() - timedelta(seconds=600)
            session.add(row)
            await session.commit()
            row_id = row.id

        stale_result = await client.call_tool("delivery_pipeline_status", {})
        stale = _payload(stale_result)
        stale_alert = next(item for item in stale["alerts"] if item["code"] == "notification_stale_sending")
        assert stale_alert["severity"] == "warning"
        assert stale_alert["record_ids"] == [row_id]
        async with get_session() as session:
            unchanged = (
                await session.execute(
                    select(AgentMailNotificationOutbox).where(AgentMailNotificationOutbox.id == row_id)
                )
            ).scalars().one()
            assert unchanged.status == "sending"

        async def recovered_notification(settings, project_slug, agent_name, message_metadata):
            return True

        monkeypatch.setattr(app_module, "emit_notification_signal", recovered_notification)
        recovered = await app_module._flush_notification_outbox_once(message_id=message_id)
        assert recovered["delivered"] == 1

        recovered_status = _payload(await client.call_tool("delivery_pipeline_status", {}))
        assert recovered_status["status"] == "ok"
        assert not any(
            alert["code"] in {"notification_failed", "notification_stale_sending"}
            for alert in recovered_status["alerts"]
        )
        async with get_session() as session:
            recovered_row = (
                await session.execute(
                    select(AgentMailNotificationOutbox).where(
                        AgentMailNotificationOutbox.id == row_id
                    )
                )
            ).scalars().one()
            assert recovered_row.status == "delivered"
