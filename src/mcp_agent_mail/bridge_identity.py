"""Canonical Datacube/Primus bridge identities and project boundaries.

Owner identity, message sender, recipient, and transport mailbox are separate
roles. A transport mailbox name must never be substituted for the sender or
owner. This module contains pure validation only; it performs no registration
or network operations.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BridgeContract:
    local_host: str
    peer_host: str
    local_owner: str
    peer_owner: str
    local_project: str
    peer_project: str


_CONTRACTS = {
    "datacube": BridgeContract(
        local_host="Datacube",
        peer_host="Primus",
        local_owner="PurpleCanyon",
        peer_owner="RoseStone",
        local_project="/home/antigravity",
        peer_project="/home/antigravity",
    ),
    "primus": BridgeContract(
        local_host="Primus",
        peer_host="Datacube",
        local_owner="RoseStone",
        peer_owner="PurpleCanyon",
        local_project="/home/antigravity",
        peer_project="/home/antigravity",
    ),
}

_RETIRED_IDENTITIES = frozenset(
    {"AmberGrove", "GreenStone", "SwiftCat"}
)
_TRANSPORT_MAILBOXES = frozenset({"TealCove"})
_ROSESTONE_BODY_PROVENANCE = re.compile(
    r"(?m)^Cross-system request from Primus agent `RoseStone` to `PurpleCanyon`\.$"
)


class BridgeIdentityError(ValueError):
    """A fail-closed bridge identity or project-contract violation."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _key(value: str) -> str:
    return str(value or "").strip().casefold()


def configured_contract(host_key: str | None = None) -> BridgeContract:
    configured = (host_key if host_key is not None else os.getenv("AGENT_MAIL_HOST_KEY", "")).strip()
    contract = _CONTRACTS.get(_key(configured))
    if contract is None:
        raise BridgeIdentityError(
            "BRIDGE_HOST_UNCONFIGURED",
            "AGENT_MAIL_HOST_KEY must be exactly Datacube or Primus; refusing host-name guessing.",
        )
    return contract


def validate_local_owner(agent_name: str, contract: BridgeContract) -> None:
    if _key(agent_name) != _key(contract.local_owner):
        raise BridgeIdentityError(
            "BRIDGE_LOCAL_OWNER_MISMATCH",
            f"Local bridge owner must be {contract.local_owner!r}; received {agent_name!r}.",
        )


def validate_peer_host(host_key: str, contract: BridgeContract) -> None:
    if _key(host_key) != _key(contract.peer_host):
        raise BridgeIdentityError(
            "BRIDGE_PEER_HOST_MISMATCH",
            f"Bridge peer must be {contract.peer_host!r}; received {host_key!r}.",
        )


def is_transport_mailbox(name: str) -> bool:
    return _key(name) in {_key(mailbox) for mailbox in _TRANSPORT_MAILBOXES}


def validate_message_agent(agent_name: str, *, role: str) -> None:
    normalized = _key(agent_name)
    if not normalized:
        raise BridgeIdentityError("BRIDGE_AGENT_REQUIRED", f"{role} agent is required.")
    if normalized in {_key(name) for name in _RETIRED_IDENTITIES}:
        raise BridgeIdentityError(
            "BRIDGE_RETIRED_IDENTITY",
            f"{agent_name!r} is a retired Agent Mail identity and cannot be used as {role}.",
        )
    if is_transport_mailbox(agent_name):
        raise BridgeIdentityError(
            "BRIDGE_TRANSPORT_IDENTITY_MISUSED",
            f"{agent_name!r} is transport-mailbox metadata, not a {role} Agent Mail identity.",
        )


def validate_agent_registration_name(agent_name: str) -> None:
    """Reject retired owners and transport mailboxes at identity creation time."""
    validate_message_agent(agent_name, role="registered")


def validate_transport_mailbox(mailbox: str) -> None:
    normalized = _key(mailbox)
    if not normalized:
        raise BridgeIdentityError("BRIDGE_TRANSPORT_MAILBOX_REQUIRED", "Transport mailbox is required when supplied.")
    if normalized in {_key(name) for name in _RETIRED_IDENTITIES}:
        raise BridgeIdentityError(
            "BRIDGE_RETIRED_TRANSPORT_IDENTITY",
            f"{mailbox!r} is retired and cannot be used as transport-mailbox metadata.",
        )


def resolve_message_provenance(
    *,
    source_agent: str,
    source_host: str,
    body_md: str,
    transport_mailbox: str | None,
    contract: BridgeContract,
) -> tuple[str, str | None]:
    """Resolve author and transport mailbox without conflating their roles.

    Older bridge payloads placed TealCove in ``source_agent`` even though the
    authenticated message body names RoseStone as its author. Accept that
    legacy envelope only when the canonical Primus-to-PurpleCanyon provenance
    line is present in the body; preserve TealCove separately as transport
    metadata. Authentication of the Primus peer remains the caller's job.
    """
    author = str(source_agent or "").strip()
    mailbox = str(transport_mailbox or "").strip() or None
    if _key(author) == _key("TealCove"):
        if mailbox and _key(mailbox) != _key(author):
            raise BridgeIdentityError(
                "BRIDGE_TRANSPORT_SOURCE_MISMATCH",
                "A TealCove source envelope must identify TealCove as its transport mailbox.",
            )
        if (
            contract.local_host != "Datacube"
            or _key(source_host) != "primus"
            or not _ROSESTONE_BODY_PROVENANCE.search(body_md or "")
        ):
            raise BridgeIdentityError(
                "BRIDGE_SOURCE_PROVENANCE_UNVERIFIABLE",
                "TealCove is transport metadata; the authenticated Primus body must identify RoseStone as author.",
            )
        author = contract.peer_owner
        mailbox = "TealCove"
    validate_message_agent(author, role="message source")
    if mailbox:
        validate_transport_mailbox(mailbox)
    return author, mailbox


def validate_local_project(project_key: str, contract: BridgeContract) -> None:
    """Reject blank projects and paths that drift into the old home spelling.

    Agent Mail supports project-scoped delivery. The process identity and peer
    route are pinned to the canonical home by the bridge contract, while other
    project identifiers remain valid. A path rooted under the canonical home
    must use the exact canonical key so case drift cannot create a second
    mailbox namespace.
    """
    normalized = str(project_key or "").strip()
    if not normalized:
        raise BridgeIdentityError(
            "BRIDGE_LOCAL_PROJECT_REQUIRED",
            "A non-empty local project key is required for bridge delivery.",
        )
    canonical = contract.local_project.rstrip("/")
    folded = normalized.casefold()
    canonical_folded = canonical.casefold()
    if normalized != contract.local_project and (
        folded == canonical_folded or folded.startswith(canonical_folded + "/")
    ):
        raise BridgeIdentityError(
            "BRIDGE_LOCAL_PROJECT_MISMATCH",
            f"Local project uses a case-drifted or nested canonical-home path; "
            f"use the exact key {contract.local_project!r} or a separate project identifier.",
        )


def validate_peer_project(project_key: str, _contract: BridgeContract) -> None:
    """Reject missing remote provenance; it may refer to any peer project."""
    normalized = str(project_key or "").strip()
    if not normalized:
        raise BridgeIdentityError(
            "BRIDGE_PEER_PROJECT_REQUIRED",
            "A non-empty peer project key is required; refusing blank-project delivery.",
        )


def validate_peer_route_project(project_key: str, contract: BridgeContract) -> None:
    """Require the configured peer route to target its canonical mailbox."""
    normalized = str(project_key or "").strip()
    if not normalized:
        raise BridgeIdentityError(
            "BRIDGE_PEER_PROJECT_REQUIRED",
            "A non-empty peer project key is required; refusing blank-project delivery.",
        )
    if normalized != contract.peer_project:
        raise BridgeIdentityError(
            "BRIDGE_PEER_PROJECT_MISMATCH",
            f"BRIDGE_PEER_PROJECT_MISMATCH: peer route must target canonical key {contract.peer_project!r}; "
            f"received {normalized!r}.",
        )


def validate_peer_delivery_project(project_key: str, contract: BridgeContract) -> None:
    """Allow scoped provenance, but reject case-only aliases of the canonical route.

    A configured peer route must use the one canonical project key. Authenticated
    inbound messages and their replies may carry other project keys as provenance.
    A case-only variant of the canonical key is never a distinct valid project.
    """
    normalized = str(project_key or "").strip()
    validate_peer_project(normalized, contract)
    if normalized.casefold() == contract.peer_project.casefold() and normalized != contract.peer_project:
        raise BridgeIdentityError(
            "BRIDGE_PEER_PROJECT_MISMATCH",
            f"BRIDGE_PEER_PROJECT_MISMATCH: case-drifted peer project {normalized!r}; "
            f"canonical key is {contract.peer_project!r}.",
        )
