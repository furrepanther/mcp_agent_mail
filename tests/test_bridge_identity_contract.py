from __future__ import annotations

import pytest

from mcp_agent_mail.bridge_identity import (
    BridgeIdentityError,
    configured_contract,
    validate_agent_registration_name,
    validate_local_project,
    validate_peer_delivery_project,
    validate_peer_project,
    validate_peer_route_project,
)


@pytest.mark.parametrize("host_key", ["Datacube", "Primus"])
def test_both_hosts_pin_local_and_peer_projects_to_lowercase_canonical_key(host_key):
    contract = configured_contract(host_key)

    assert contract.local_project == "/home/antigravity"
    assert contract.peer_project == "/home/antigravity"
    validate_local_project("/home/antigravity", contract)
    validate_peer_project("/remote/other-project", contract)
    validate_peer_delivery_project("/remote/other-project", contract)
    validate_peer_route_project("/home/antigravity", contract)


@pytest.mark.parametrize("host_key", ["Datacube", "Primus"])
def test_both_hosts_reject_case_drifted_peer_route_project(host_key):
    contract = configured_contract(host_key)

    with pytest.raises(BridgeIdentityError) as raised:
        validate_peer_route_project("/home/Antigravity", contract)

    assert raised.value.code == "BRIDGE_PEER_PROJECT_MISMATCH"
    with pytest.raises(BridgeIdentityError) as delivery_raised:
        validate_peer_delivery_project("/home/Antigravity", contract)

    assert delivery_raised.value.code == "BRIDGE_PEER_PROJECT_MISMATCH"


@pytest.mark.parametrize("host_key", ["Datacube", "Primus"])
@pytest.mark.parametrize("project_key", ["/home/Antigravity", "/home/Antigravity/runtime", "/home/antigravity/runtime"])
def test_both_hosts_reject_case_drifted_or_nested_canonical_home_project(host_key, project_key):
    with pytest.raises(BridgeIdentityError) as raised:
        validate_local_project(project_key, configured_contract(host_key))

    assert raised.value.code == "BRIDGE_LOCAL_PROJECT_MISMATCH"


@pytest.mark.parametrize("host_key", ["Datacube", "Primus"])
@pytest.mark.parametrize("project_key", ["/home/alpha", "/home/beta", "Backend"])
def test_both_hosts_preserve_separate_project_scoped_mailboxes(host_key, project_key):
    validate_local_project(project_key, configured_contract(host_key))


@pytest.mark.parametrize(
    ("validator", "code"),
    [
        (validate_local_project, "BRIDGE_LOCAL_PROJECT_REQUIRED"),
        (validate_peer_project, "BRIDGE_PEER_PROJECT_REQUIRED"),
    ],
)
def test_project_validators_reject_blank_keys(validator, code):
    with pytest.raises(BridgeIdentityError) as raised:
        validator("", configured_contract("Datacube"))

    assert raised.value.code == code


@pytest.mark.parametrize("name", ["TealCove", "AmberGrove", "GreenStone", "SwiftCat"])
def test_transport_and_retired_aliases_cannot_be_registered(name):
    with pytest.raises(BridgeIdentityError) as raised:
        validate_agent_registration_name(name)

    assert raised.value.code in {
        "BRIDGE_TRANSPORT_IDENTITY_MISUSED",
        "BRIDGE_RETIRED_IDENTITY",
    }
