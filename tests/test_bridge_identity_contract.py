from __future__ import annotations

import pytest

from mcp_agent_mail.bridge_identity import (
    BridgeIdentityError,
    canonical_project_for_host,
    configured_contract,
    is_legacy_identity,
    is_transport_mailbox_identity,
    validate_local_identity,
    validate_peer_identity,
    validate_remote_recipient,
)


@pytest.mark.parametrize(
    ("host_key", "local_agent", "peer_host", "peer_agent"),
    [
        ("Datacube", "PurpleCanyon", "Primus", "RoseStone"),
        ("Primus", "RoseStone", "Datacube", "PurpleCanyon"),
    ],
)
def test_canonical_host_contract(host_key, local_agent, peer_host, peer_agent, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", host_key)
    contract = configured_contract()
    assert contract.local_agent == local_agent
    assert contract.peer_host == peer_host
    assert contract.peer_agent == peer_agent
    assert validate_local_identity(local_agent) == contract
    assert validate_peer_identity(peer_host, peer_agent) == contract
    assert validate_remote_recipient(peer_host, peer_agent) == contract


def test_host_guessing_is_rejected(monkeypatch):
    monkeypatch.delenv("AGENT_MAIL_HOST_KEY", raising=False)
    with pytest.raises(BridgeIdentityError, match="AGENT_MAIL_HOST_KEY is required"):
        configured_contract()


@pytest.mark.parametrize(
    ("host_key", "project_key"),
    [
        ("Datacube", "/home/Antigravity"),
        ("DatacubeWSL", "/home/Antigravity"),
        ("Primus", "/home/antigravity"),
        ("PrimusWSL", "/home/antigravity"),
    ],
)
def test_bare_bridge_recipient_uses_canonical_host_project(host_key, project_key):
    assert canonical_project_for_host(host_key) == project_key


def test_unknown_bridge_host_has_no_default_project():
    with pytest.raises(BridgeIdentityError, match="no canonical bridge project mapping"):
        canonical_project_for_host("Windows")


@pytest.mark.parametrize(
    "bad_agent",
    ["SwiftCat", "AmberGrove", "GreenStone", "mister-fixit", "TealCove"],
)
def test_retired_identity_is_rejected_on_both_directions(bad_agent, monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    with pytest.raises(BridgeIdentityError):
        validate_local_identity(bad_agent)
    with pytest.raises(BridgeIdentityError):
        validate_remote_recipient("Primus", bad_agent)


def test_tealcove_is_retired_not_a_transport_identity():
    assert is_transport_mailbox_identity("TealCove") is False
    assert is_legacy_identity("TealCove") is True


def test_wrong_peer_identity_and_host_are_rejected(monkeypatch):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Datacube")
    with pytest.raises(BridgeIdentityError, match="retired"):
        validate_peer_identity("Primus", "TealCove")
    with pytest.raises(BridgeIdentityError, match="not the configured peer"):
        validate_peer_identity("Windows", "RoseStone")

