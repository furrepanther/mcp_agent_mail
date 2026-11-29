"""Canonical cross-host Agent Mail bridge identity contract.

The bridge has one canonical Agent Mail owner identity per host: PurpleCanyon
on Datacube and RoseStone on Primus. Transport process metadata is not a
separate Agent Mail identity. Retired identities remain blocked at every
admission and outbound boundary. Keeping this contract in a small,
dependency-free module makes admission and outbound paths use the same rules.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

LEGACY_IDENTITIES = frozenset(
    {
        "AmberGrove",
        "GreenStone",
        "TealCove",
        "SwiftCat",
        "mister-fixit",
    }
)

# Bridge transport processes use the canonical owner identity; there are no
# transport-only Agent Mail principals.
TRANSPORT_MAILBOX_IDENTITIES: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class BridgePeerContract:
    local_host: str
    local_agent: str
    peer_host: str
    peer_agent: str


_CONTRACTS = {
    "datacube": BridgePeerContract(
        local_host="Datacube",
        local_agent="PurpleCanyon",
        peer_host="Primus",
        peer_agent="RoseStone",
    ),
    "datacubewsl": BridgePeerContract(
        local_host="Datacube",
        local_agent="PurpleCanyon",
        peer_host="Primus",
        peer_agent="RoseStone",
    ),
    "primus": BridgePeerContract(
        local_host="Primus",
        local_agent="RoseStone",
        peer_host="Datacube",
        peer_agent="PurpleCanyon",
    ),
    "primuswsl": BridgePeerContract(
        local_host="Primus",
        local_agent="RoseStone",
        peer_host="Datacube",
        peer_agent="PurpleCanyon",
    ),
}

_CANONICAL_PROJECT_BY_HOST = {
    "datacube": "/home/Antigravity",
    "datacubewsl": "/home/Antigravity",
    "primus": "/home/antigravity",
    "primuswsl": "/home/antigravity",
}


class BridgeIdentityError(ValueError):
    """A fail-closed bridge identity violation."""

    def __init__(self, code: str, message: str, *, data: dict[str, str] | None = None):
        super().__init__(message)
        self.code = code
        self.data = data or {}


def normalize_host(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (value or "").strip().lower())


def is_supported_bridge_host(value: str) -> bool:
    """Return whether a recipient suffix names either canonical bridge host."""
    return normalize_host(value) in _CONTRACTS


def canonical_project_for_host(host_key: str) -> str:
    """Return the pinned mailbox project used for bare canonical recipients."""
    normalized_host = normalize_host(host_key)
    project_key = _CANONICAL_PROJECT_BY_HOST.get(normalized_host)
    if project_key is None:
        raise BridgeIdentityError(
            "BRIDGE_HOST_UNSUPPORTED",
            f"Host {host_key!r} has no canonical bridge project mapping.",
            data={"host_key": host_key},
        )
    return project_key


def is_legacy_identity(value: str) -> bool:
    return (value or "").strip().casefold() in {item.casefold() for item in LEGACY_IDENTITIES}


def is_transport_mailbox_identity(value: str) -> bool:
    """Return whether a name belongs to a transport mailbox, not a bridge owner."""
    return (value or "").strip().casefold() in TRANSPORT_MAILBOX_IDENTITIES


def configured_contract() -> BridgePeerContract:
    raw = os.getenv("AGENT_MAIL_HOST_KEY", "").strip()
    if not raw:
        raise BridgeIdentityError(
            "BRIDGE_HOST_UNCONFIGURED",
            "AGENT_MAIL_HOST_KEY is required for cross-host Agent Mail; refusing hostname guessing.",
        )
    contract = _CONTRACTS.get(normalize_host(raw))
    if contract is None:
        raise BridgeIdentityError(
            "BRIDGE_HOST_UNSUPPORTED",
            f"AGENT_MAIL_HOST_KEY={raw!r} is not a canonical Datacube or Primus host.",
            data={"configured_host": raw},
        )
    return contract


def validate_peer_identity(source_host: str, source_agent: str) -> BridgePeerContract:
    contract = configured_contract()
    normalized_host = normalize_host(source_host)
    normalized_agent = (source_agent or "").strip().casefold()
    if not normalized_host or not normalized_agent:
        raise BridgeIdentityError(
            "BRIDGE_SOURCE_IDENTITY_REQUIRED",
            "source_host and source_agent are required for cross-host delivery.",
        )
    if is_legacy_identity(source_agent):
        raise BridgeIdentityError(
            "BRIDGE_RETIRED_IDENTITY",
            f"Bridge source identity {source_agent!r} is retired; refusing stale-mail admission.",
            data={"source_host": source_host, "source_agent": source_agent},
        )
    if is_transport_mailbox_identity(source_agent):
        raise BridgeIdentityError(
            "BRIDGE_TRANSPORT_IDENTITY_MISUSED",
            f"{source_agent!r} is a transport mailbox, not the {contract.peer_host} bridge owner; "
            f"expected {contract.peer_agent!r}.",
            data={
                "field": "source_agent",
                "identity_role": "transport_mailbox",
                "required_role": "peer_owner",
                "expected_agent": contract.peer_agent,
                "source_host": source_host,
                "source_agent": source_agent,
            },
        )
    if normalized_host != normalize_host(contract.peer_host):
        raise BridgeIdentityError(
            "BRIDGE_PEER_HOST_MISMATCH",
            f"Bridge source host {source_host!r} is not the configured peer {contract.peer_host!r}.",
            data={"expected_host": contract.peer_host, "source_host": source_host},
        )
    if normalized_agent != contract.peer_agent.casefold():
        raise BridgeIdentityError(
            "BRIDGE_PEER_IDENTITY_MISMATCH",
            f"Bridge source identity {source_agent!r} is not canonical for {contract.peer_host}: "
            f"expected {contract.peer_agent!r}.",
            data={"expected_agent": contract.peer_agent, "source_agent": source_agent},
        )
    return contract


def validate_local_identity(agent_name: str) -> BridgePeerContract:
    contract = configured_contract()
    normalized = (agent_name or "").strip().casefold()
    if is_legacy_identity(agent_name):
        raise BridgeIdentityError(
            "BRIDGE_RETIRED_IDENTITY",
            f"Bridge local identity {agent_name!r} is retired; refusing stale-mail transmission.",
            data={"agent_name": agent_name},
        )
    if is_transport_mailbox_identity(agent_name):
        raise BridgeIdentityError(
            "BRIDGE_TRANSPORT_IDENTITY_MISUSED",
            f"{agent_name!r} is a transport mailbox, not the local bridge owner; "
            f"expected {contract.local_agent!r}.",
            data={
                "field": "agent_name",
                "identity_role": "transport_mailbox",
                "required_role": "local_owner",
                "expected_agent": contract.local_agent,
                "agent_name": agent_name,
            },
        )
    if normalized != contract.local_agent.casefold():
        raise BridgeIdentityError(
            "BRIDGE_LOCAL_IDENTITY_MISMATCH",
            f"Bridge local identity {agent_name!r} is not canonical for {contract.local_host}: "
            f"expected {contract.local_agent!r}.",
            data={"expected_agent": contract.local_agent, "agent_name": agent_name},
        )
    return contract


def validate_remote_recipient(host_key: str, agent_name: str) -> BridgePeerContract:
    contract = configured_contract()
    normalized_host = normalize_host(host_key)
    normalized_agent = (agent_name or "").strip().casefold()
    if is_legacy_identity(agent_name):
        raise BridgeIdentityError(
            "BRIDGE_RETIRED_IDENTITY",
            f"Bridge destination identity {agent_name!r} is retired; refusing stale-mail transmission.",
            data={"dest_host": host_key, "dest_agent": agent_name},
        )
    if is_transport_mailbox_identity(agent_name):
        raise BridgeIdentityError(
            "BRIDGE_TRANSPORT_IDENTITY_MISUSED",
            f"{agent_name!r} is a transport mailbox, not the {contract.peer_host} bridge owner; "
            f"expected {contract.peer_agent!r}.",
            data={
                "field": "dest_agent",
                "identity_role": "transport_mailbox",
                "required_role": "peer_owner",
                "expected_agent": contract.peer_agent,
                "dest_host": host_key,
                "dest_agent": agent_name,
            },
        )
    if normalized_host != normalize_host(contract.peer_host) or normalized_agent != contract.peer_agent.casefold():
        raise BridgeIdentityError(
            "BRIDGE_DESTINATION_IDENTITY_MISMATCH",
            f"Bridge destination must be {contract.peer_agent}@{contract.peer_host}; "
            f"received {agent_name}@{host_key}.",
            data={
                "expected_host": contract.peer_host,
                "expected_agent": contract.peer_agent,
                "dest_host": host_key,
                "dest_agent": agent_name,
            },
        )
    return contract
