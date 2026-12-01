from __future__ import annotations

import asyncio

from sqlalchemy import select
from typer.testing import CliRunner

from mcp_agent_mail import cli as cli_module
from mcp_agent_mail.cli import app
from mcp_agent_mail.db import get_session
from mcp_agent_mail.models import AgentMailPeer

runner = CliRunner()


def test_bridge_configure_peer_uses_scoped_token_without_echoing_it(isolated_env, monkeypatch):
    token = "test-primus-peer-token"
    monkeypatch.setenv("AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS", token)

    result = runner.invoke(
        app,
        [
            "mail",
            "bridge-configure-peer",
            "--host",
            "Primus",
            "--api-url",
            "http://127.0.0.1:18766/api/",
            "--project-key",
            "/usr/production",
        ],
    )

    assert result.exit_code == 0
    assert '"host_key": "Primus"' in result.stdout
    assert '"auth_configured": true' in result.stdout
    assert token not in result.stdout

    async def read_peer() -> AgentMailPeer:
        async with get_session() as session:
            peers = (await session.execute(select(AgentMailPeer))).scalars().all()
            peer = next((candidate for candidate in peers if candidate.host_key == "Primus"), None)
            assert peer is not None
            return peer

    peer = asyncio.run(read_peer())
    assert peer.api_url == "http://127.0.0.1:18766/api/"
    assert peer.project_key == "/usr/production"
    assert peer.bridge_protocol_version == 1
    assert peer.auth_token_hash != token


def test_bridge_configure_peer_fails_loudly_without_scoped_token(isolated_env, monkeypatch):
    monkeypatch.delenv("AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS", raising=False)

    result = runner.invoke(
        app,
        [
            "mail",
            "bridge-configure-peer",
            "--host",
            "Primus",
            "--api-url",
            "http://127.0.0.1:18766/api/",
            "--project-key",
            "/usr/production",
        ],
    )

    assert result.exit_code != 0
    assert "AGENT_MAIL_BRIDGE_PEER_TOKEN_PRIMUS" in result.output


def test_bridge_transport_loop_logs_preexisting_blocked_alert_without_processing(monkeypatch):
    result_payload = {
        "processed": 0,
        "delivered": 0,
        "blocked": 1,
        "retry": 0,
        "failed": 0,
        "alerts": [
            {
                "code": "bridge_delivery_blocked",
                "severity": "error",
                "count": 1,
                "record_ids": [73],
                "operator_action": "provision the canonical peer token",
                "body_md": "private body must not be logged",
            }
        ],
        "results": [{"body_md": "another private body must not be logged"}],
    }
    monkeypatch.setattr(cli_module, "_call_local_agent_mail_tool", lambda *args, **kwargs: result_payload)

    result = runner.invoke(app, ["mail", "bridge-transport-loop", "--once"])

    assert result.exit_code == 0
    assert "bridge_delivery_blocked" in result.stdout
    assert "73" in result.stdout
    assert "private body" not in result.stdout


def test_bridge_transport_log_summary_is_bounded_and_deduplicates_steady_state():
    payload = {
        "processed": 0,
        "delivered": 0,
        "blocked": 1,
        "retry": 0,
        "failed": 0,
        "alerts": [
            {
                "code": "bridge_delivery_blocked",
                "severity": "error",
                "count": 1,
                "record_ids": [73],
                "operator_action": "provision the canonical peer token",
                "body_md": "must not escape",
            }
        ],
        "results": [{"body_md": "must not escape"}],
    }

    summary = cli_module._bridge_transport_result_summary(payload)
    should_emit, signature = cli_module._bridge_transport_should_emit(summary, None)
    repeated, repeated_signature = cli_module._bridge_transport_should_emit(summary, signature)
    cleared_summary = cli_module._bridge_transport_result_summary({"processed": 0, "alerts": []})
    cleared, _ = cli_module._bridge_transport_should_emit(cleared_summary, signature)

    assert should_emit is True
    assert repeated is False
    assert repeated_signature == signature
    assert cleared is True
    assert "body_md" not in str(summary)
    assert "must not escape" not in str(summary)


def test_bridge_transport_summary_bounds_untrusted_fields_and_handles_bad_counts():
    oversized = "x" * 1000
    payload = {
        "processed": oversized,
        "delivered": "not-a-count",
        "blocked": 1 << 100,
        "retry": True,
        "alerts": [
            {
                "code": oversized,
                "severity": "error\nforged-entry",
                "operator_action": oversized,
                "count": -1,
                "record_ids": [1, True, "2", 3, 1 << 100],
            }
            for _ in range(30)
        ],
    }

    summary = cli_module._bridge_transport_result_summary(payload)
    should_emit, _ = cli_module._bridge_transport_should_emit(summary, None)

    assert should_emit is True
    assert summary["processed"] == "invalid"
    assert summary["delivered"] == "invalid"
    assert summary["blocked"] == "invalid"
    assert summary["retry"] == "invalid"
    assert len(summary["alerts"]) == 25
    assert len(summary["alerts"][0]["code"]) == 80
    assert summary["alerts"][0]["severity"] == "errorforged-entry"
    assert len(summary["alerts"][0]["operator_action"]) == 200
    assert summary["alerts"][0]["count"] == "invalid"
    assert summary["alerts"][0]["record_ids"] == [1, 3]


def test_bridge_transport_loop_emits_recovery_after_a_transport_error(monkeypatch):
    result_payload = {"processed": 0, "delivered": 0, "blocked": 0, "retry": 0, "failed": 0, "alerts": []}
    responses = iter([TimeoutError("sensitive request details"), result_payload])
    events = []
    sleeps = 0

    def fake_call(*args, **kwargs):
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    class StopLoop(Exception):
        pass

    def stop_after_recovery(_seconds):
        nonlocal sleeps
        sleeps += 1
        if sleeps == 2:
            raise StopLoop

    monkeypatch.setattr(cli_module, "_call_local_agent_mail_tool", fake_call)
    monkeypatch.setattr(cli_module.console, "print_json", lambda *, data: events.append(data))
    monkeypatch.setattr(cli_module.time, "sleep", stop_after_recovery)

    try:
        cli_module.mail_bridge_transport_loop(once=False)
    except StopLoop:
        pass
    else:
        raise AssertionError("test loop did not reach its controlled stop")

    assert [event["event"] for event in events] == ["bridge_transport_error", "bridge_transport_recovered"]
    assert events[0]["error_type"] == "TimeoutError"
    assert "sensitive request details" not in str(events)
    assert events[1]["delivered"] == 0
