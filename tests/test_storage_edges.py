from __future__ import annotations

import base64
import contextlib
import json
import os
import secrets
import socket
import time
from pathlib import Path

import pytest
from fastmcp import Client

import mcp_agent_mail.storage as storage_module
from mcp_agent_mail.app import build_mcp_server
from mcp_agent_mail.config import get_settings
from mcp_agent_mail.storage import AsyncFileLock


@pytest.mark.asyncio
async def test_data_uri_embed_without_conversion(isolated_env, monkeypatch):
    # Disable server conversion so inline images remain as data URIs
    monkeypatch.setenv("CONVERT_IMAGES", "false")
    from mcp_agent_mail import config as _config
    # Avoid asserting on a blind Exception type; just test settings cache clear path
    with contextlib.suppress(Exception):
        raise RuntimeError("noop")
    with contextlib.suppress(Exception):
        _config.clear_settings_cache()
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/backend"})
        await client.call_tool(
            "register_agent",
            {"project_key": "Backend", "program": "codex", "model": "gpt-5", "name": "BlueLake"},
        )
        # Craft tiny red dot webp data URI
        payload = base64.b64encode(b"dummy").decode("ascii")
        body = f"Inline ![x](data:image/webp;base64,{payload})"
        res = await client.call_tool(
            "send_message",
            {
                "project_key": "Backend",
                "sender_name": "BlueLake",
                "to": ["BlueLake"],
                "subject": "InlineImg",
                "body_md": body,
                "convert_images": False,
            },
        )
        attachments = (res.data.get("deliveries") or [{}])[0].get("payload", {}).get("attachments") or []
        assert any(att.get("type") == "inline" for att in attachments)


@pytest.mark.asyncio
async def test_missing_file_path_in_markdown_and_originals_toggle(isolated_env, monkeypatch):
    # Originals disabled then enabled
    storage = Path(get_settings().storage.root).expanduser().resolve()
    image_path = storage.parent / "nope.png"
    if image_path.exists():
        image_path.unlink()

    # First: originals disabled
    monkeypatch.setenv("KEEP_ORIGINAL_IMAGES", "false")
    from mcp_agent_mail import config as _config
    with contextlib.suppress(Exception):
        _config.clear_settings_cache()
    server = build_mcp_server()
    async with Client(server) as client:
        await client.call_tool("ensure_project", {"human_key": "/backend"})
        registration = await client.call_tool(
            "register_agent",
            {"project_key": "Backend", "program": "codex", "model": "gpt-5", "name": "GreenCastle"},
        )
        registration_token = registration.data["registration_token"]
        res = await client.call_tool(
            "send_message",
            {
                "project_key": "Backend",
                "sender_name": "GreenCastle",
                "sender_token": registration.data["registration_token"],
                "to": ["GreenCastle"],
                "subject": "MissingPath",
                "body_md": f"![x]({image_path})",
            },
        )
        assert res.data.get("deliveries")


    # Now originals enabled
    monkeypatch.setenv("KEEP_ORIGINAL_IMAGES", "true")
    with contextlib.suppress(Exception):
        _config.clear_settings_cache()
    server2 = build_mcp_server()
    async with Client(server2) as client2:
        await client2.call_tool(
            "register_agent",
            {
                "project_key": "Backend",
                "program": "codex",
                "model": "gpt-5",
                "name": "GreenCastle",
                "registration_token": registration_token,
            },
        )
        res2 = await client2.call_tool(
            "send_message",
            {
                "project_key": "Backend",
                "sender_name": "GreenCastle",
                "sender_token": registration.data["registration_token"],
                "to": ["GreenCastle"],
                "subject": "MissingPath2",
                "body_md": f"![x]({image_path})",
            },
        )
        assert res2.data.get("deliveries")


@pytest.mark.asyncio
async def test_async_file_lock_recovers_stale(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_ENVIRONMENT", "development")
    lock_path = tmp_path / ".archive.lock"
    owner_token = secrets.token_hex(16)
    lock_path.write_text(owner_token, encoding="ascii")
    stale_time = time.time() - 120
    os.utime(lock_path, (stale_time, stale_time))
    metadata_path = tmp_path / f"{lock_path.name}.owner.json"
    metadata_path.write_text(
        json.dumps(
            {
                "pid": 999_999,
                "host": socket.gethostname(),
                "owner_token": owner_token,
                "created_ts": stale_time,
            }
        )
    )

    lock = AsyncFileLock(lock_path, timeout_seconds=0.1, stale_timeout_seconds=1.0)
    async with lock:
        current = json.loads(metadata_path.read_text())
        assert current.get("pid") == os.getpid()

    # Metadata should be cleaned up after release
    assert not metadata_path.exists()
    assert not lock_path.exists()


def test_async_file_lock_finalizer_tolerates_module_teardown(tmp_path, monkeypatch):
    """Interpreter shutdown must not turn telemetry cleanup into stderr noise."""
    lock = AsyncFileLock(tmp_path / ".archive.lock")
    monkeypatch.setattr(storage_module, "_ACTIVE_LOCK_INSTANCES", None)
    monkeypatch.setattr(storage_module, "_LOCK_INSTANCES_GUARD", None)

    # Simulate CPython clearing module globals before remaining instances are
    # finalized.  The destructor must be a no-op rather than raising.
    lock.__del__()


@pytest.mark.asyncio
async def test_notification_signal_write_failure_releases_debounce_reservation(isolated_env, monkeypatch, tmp_path):
    from mcp_agent_mail.config import clear_settings_cache

    monkeypatch.setenv("NOTIFICATIONS_ENABLED", "true")
    monkeypatch.setenv("NOTIFICATIONS_SIGNALS_DIR", str(tmp_path / "signals"))
    monkeypatch.setenv("NOTIFICATIONS_DEBOUNCE_MS", "60000")
    clear_settings_cache()
    settings = get_settings()
    key = ("notification-test", "BlueLake")
    storage_module._SIGNAL_DEBOUNCE.pop(key, None)
    original_to_thread = storage_module._to_thread

    async def fail_write(*args, **kwargs):
        raise OSError("simulated signal filesystem failure")

    monkeypatch.setattr(storage_module, "_to_thread", fail_write)
    with pytest.raises(OSError, match="simulated signal filesystem failure"):
        await storage_module.emit_notification_signal(
            settings,
            key[0],
            key[1],
            {"id": 41, "from": "Sender", "subject": "retry me"},
        )
    assert key not in storage_module._SIGNAL_DEBOUNCE

    monkeypatch.setattr(storage_module, "_to_thread", original_to_thread)
    assert await storage_module.emit_notification_signal(
        settings,
        key[0],
        key[1],
        {"id": 41, "from": "Sender", "subject": "retry me"},
    )
    assert (tmp_path / "signals" / "projects" / key[0] / "agents" / f"{key[1]}.signal").exists()
    storage_module._SIGNAL_DEBOUNCE.pop(key, None)
