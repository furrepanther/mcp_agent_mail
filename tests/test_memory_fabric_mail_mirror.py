from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest

import mcp_agent_mail.app as app_module
from mcp_agent_mail.bridge_identity import BridgeIdentityError


@pytest.mark.parametrize(
    "subject, body_md",
    [
        (
            "Primus Core service outage: inference unavailable",
            "AG-Share-ID: primus-share-123",
        ),
        (
            "Primus Core service restored: inference available",
            "agshare:primus:share-456",
        ),
        (
            "Cross-system update",
            "AG-Share-ID: primus-share-789\n"
            "Agent-Mail-Control: executable=false\n"
            "Informational cross-system coordination",
        ),
    ],
)
def test_machine_coordination_notice_is_classified_out_of_memory_mirroring(subject, body_md):
    assert app_module._is_machine_coordination_notice({"subject": subject}, body_md) is True


def test_executable_shared_work_is_not_filtered_from_memory_mirroring():
    body_md = (
        "AG-Share-ID: primus-share-123\n"
        "Agent-Mail-Control: executable=false\n"
        "Executable=true: run the accepted repair work order"
    )
    assert app_module._is_machine_coordination_notice({"subject": "Repair work order"}, body_md) is False


@pytest.mark.asyncio
async def test_machine_coordination_notice_never_schedules_memory_write(monkeypatch):
    async def unexpected_to_thread(*args, **kwargs):
        raise AssertionError("coordination notice must not reach Memory Fabric storage")

    def unexpected_create_task(*args, **kwargs):
        raise AssertionError("coordination notice must not schedule a Memory Fabric task")

    monkeypatch.setattr(app_module.asyncio, "to_thread", unexpected_to_thread)
    monkeypatch.setattr(app_module.asyncio, "create_task", unexpected_create_task)
    settings: Any = SimpleNamespace(memory_fabric_mirror_enabled=True)
    payload = {
        "id": "notice-123",
        "subject": "Primus Core service outage: inference unavailable",
    }
    body_md = "AG-Share-ID: primus-share-123"

    await app_module._mirror_message_to_memory_fabric(
        settings, cast(Any, None), cast(Any, None), [], payload, body_md
    )
    app_module._schedule_memory_fabric_mail_mirror(
        settings, cast(Any, None), cast(Any, None), [], payload, body_md
    )


@pytest.mark.asyncio
async def test_memory_mirror_records_the_current_host_as_source_runner(monkeypatch):
    calls = []

    class FakeMemoryClient:
        def call_tool(self, name, arguments):
            calls.append((name, arguments))
            return {"ok": True}

    module: Any = ModuleType("memfab_mcp_client")
    module.get_shared_memfab_client = lambda: FakeMemoryClient()
    monkeypatch.setitem(sys.modules, "memfab_mcp_client", module)
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", "Primus")
    settings: Any = SimpleNamespace(
        memory_fabric_mirror_enabled=True,
        memory_fabric_mirror_client_lib="",
        memory_fabric_mirror_timeout_seconds=5,
    )
    project: Any = SimpleNamespace(human_key="/home/antigravity", slug="antigravity")
    sender: Any = SimpleNamespace(name="RoseStone")

    await app_module._mirror_message_to_memory_fabric(
        settings,
        project,
        sender,
        ["RoseStone"],
        {"id": 42, "subject": "Host attribution", "created_ts": "2026-11-25T00:00:00Z"},
        "ordinary message",
    )

    assert len(calls) == 1
    assert calls[0][0] == "memory_store"
    assert calls[0][1]["source_runner"] == "Primus"


@pytest.mark.parametrize("invalid_host", ["GreenStone", "unknown-host", ""])
def test_memory_mirror_host_identity_fails_closed(monkeypatch, invalid_host):
    monkeypatch.setenv("AGENT_MAIL_HOST_KEY", invalid_host)
    monkeypatch.setenv("ANTIGRAVITY_PLATFORM_ID", "Primus")

    with pytest.raises(BridgeIdentityError):
        app_module._agent_mail_host_key()
