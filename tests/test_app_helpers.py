from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from fastmcp import Client, Context

from mcp_agent_mail.app import (
    ToolExecutionError,
    _apply_tool_output_format,
    _enforce_capabilities,
    _extract_structured_payload,
    _iso,
    _latest_filesystem_activity,
    _latest_git_activity,
    _parse_iso,
    _parse_json_safely,
    _project_workspace_path,
    build_mcp_server,
)


def test_iso_and_parse_helpers():
    now = datetime(2025, 1, 1, tzinfo=timezone.utc)
    assert _iso(now).endswith("+00:00")
    assert _iso(now.isoformat()).endswith("+00:00")
    assert _iso("not-iso") == "not-iso"

    parsed = _parse_iso("2025-01-01T00:00:00Z")
    assert parsed is not None and parsed.year == 2025
    assert _parse_iso("bad-value") is None

    raw = '{"a": 1}'
    assert _parse_json_safely(raw) == {"a": 1}
    fenced = """```json\n{\n  \"x\": 2\n}\n```"""
    assert _parse_json_safely(fenced) == {"x": 2}
    noisy = "xxx {\n \"y\": 3\n} yyy"
    assert _parse_json_safely(noisy) == {"y": 3}


def test_enforce_capabilities_denied():
    # Minimal stand-in that matches the Context metadata surface
    class DummyCtx:
        def __init__(self):
            self.metadata = {"allowed_capabilities": ["read", "audit"]}

    # Call through and expect a ToolExecutionError with explanatory message
    with pytest.raises(ToolExecutionError) as exc:
        _enforce_capabilities(cast(Context, DummyCtx()), {"write"}, "send_message")
    assert "requires capabilities" in str(exc.value)


def test_latest_filesystem_activity_returns_max(tmp_path) -> None:
    older = tmp_path / "older.txt"
    newer = tmp_path / "newer.txt"
    older.write_text("old", encoding="utf-8")
    newer.write_text("new", encoding="utf-8")

    old_ts = datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp()
    new_ts = datetime(2025, 1, 2, tzinfo=timezone.utc).timestamp()
    os.utime(older, (old_ts, old_ts))
    os.utime(newer, (new_ts, new_ts))

    latest = _latest_filesystem_activity([older, newer])

    assert latest is not None
    assert latest == datetime.fromtimestamp(new_ts, tz=timezone.utc)


def test_latest_filesystem_activity_reports_stat_failures(tmp_path, monkeypatch, caplog) -> None:
    import mcp_agent_mail.app as app_module

    target = (tmp_path / "unreadable.txt").resolve()
    target.write_text("data", encoding="utf-8")
    original_stat = Path.stat

    def failing_stat(path, *args, **kwargs):
        if path == target:
            raise PermissionError("inaccessible")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", failing_stat)
    with caplog.at_level(logging.WARNING, logger=app_module.__name__):
        assert _latest_filesystem_activity([target]) is None

    record = next(r for r in caplog.records if r.message == "project_activity.filesystem_stat_incomplete")
    assert record.failed_path_count == 1
    assert record.error_type == "PermissionError"


def test_latest_git_activity_reports_lookup_failures(tmp_path, caplog) -> None:
    import mcp_agent_mail.app as app_module

    class BrokenRepo:
        working_tree_dir = str(tmp_path)

        def iter_commits(self, **_kwargs):
            raise RuntimeError("git history unavailable")

    with caplog.at_level(logging.WARNING, logger=app_module.__name__):
        assert _latest_git_activity(BrokenRepo(), [tmp_path / "activity.py"]) is None

    record = next(r for r in caplog.records if r.message == "project_activity.git_lookup_incomplete")
    assert record.failed_path_count == 1
    assert record.sample_phase == "git_history"
    assert record.error_type == "RuntimeError"


def test_project_workspace_path_reports_invalid_path(caplog) -> None:
    import mcp_agent_mail.app as app_module

    class InvalidPath:
        def __fspath__(self):
            raise RuntimeError("invalid workspace source")

    with caplog.at_level(logging.WARNING, logger=app_module.__name__):
        assert _project_workspace_path(SimpleNamespace(human_key=InvalidPath())) is None

    record = next(r for r in caplog.records if r.message == "project_activity.workspace_path_invalid")
    assert record.error_type == "RuntimeError"


def test_structured_payload_read_failure_is_reported(caplog) -> None:
    import mcp_agent_mail.app as app_module

    class BrokenResult:
        @property
        def structured_content(self):
            raise RuntimeError("unavailable")

    result = BrokenResult()
    with caplog.at_level(logging.WARNING, logger=app_module.__name__):
        payload, setter = _extract_structured_payload(result)

    assert payload is result
    assert setter is None
    assert any(r.message == "tool_output.structured_payload_read_failed" for r in caplog.records)


@pytest.mark.asyncio
async def test_tool_output_setter_fallback_is_reported(monkeypatch, caplog) -> None:
    import mcp_agent_mail.app as app_module

    monkeypatch.setattr(
        app_module,
        "_resolve_output_format",
        lambda *_args: SimpleNamespace(resolved="toon", source="request", requested="toon"),
    )
    monkeypatch.setattr(
        app_module,
        "_extract_structured_payload",
        lambda _result: (
            {"ok": True},
            lambda _value: (_ for _ in ()).throw(RuntimeError("write failed")),
        ),
    )
    monkeypatch.setattr(app_module, "_encode_payload_to_toon_sync", lambda *_args, **_kwargs: "encoded")

    with caplog.at_level(logging.WARNING, logger=app_module.__name__):
        formatted = await _apply_tool_output_format(
            object(),
            ctx=None,
            tool_name="sample_tool",
            settings=object(),
            format_value="toon",
        )

    assert formatted == "encoded"
    record = next(r for r in caplog.records if r.message == "tool_output.structured_payload_write_failed")
    assert record.tool_name == "sample_tool"
    assert record.error_type == "RuntimeError"


def test_parse_json_safely_reports_unusable_response(caplog) -> None:
    import mcp_agent_mail.app as app_module

    response = "not a structured response"
    with caplog.at_level(logging.WARNING, logger=app_module.__name__):
        assert _parse_json_safely(response) is None

    record = next(r for r in caplog.records if r.message == "llm.structured_response_parse_failed")
    assert record.response_chars == len(response)
    assert response not in record.getMessage()


@pytest.mark.asyncio
async def test_tool_metrics_resource_populates_after_calls(isolated_env):
    server = build_mcp_server()
    async with Client(server) as client:
        # call a couple tools to increment metrics
        res = await client.call_tool("health_check", {})
        assert res.data["status"] == "ok"
        await client.call_tool("ensure_project", {"human_key": "/backend"})

        # tooling metrics resource
        metrics_blocks = await client.read_resource("resource://tooling/metrics?format=json")
        assert metrics_blocks and metrics_blocks[0].text
        # the text is JSON; ensure tools list contains health_check
        assert "health_check" in metrics_blocks[0].text

