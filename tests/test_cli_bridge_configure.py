from __future__ import annotations

import asyncio

from sqlalchemy import select
from typer.testing import CliRunner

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
