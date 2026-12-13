from __future__ import annotations

import pytest
import typer

import mcp_agent_mail.cli as cli


def _run_loop(*, once: bool) -> None:
    cli.mail_bridge_transport_loop(
        api_url="http://127.0.0.1:8766/api/",
        interval_s=1,
        dest_host="Primus",
        limit=5,
        max_attempts=3,
        timeout_s=1,
        once=once,
    )


def _status(*, blocked: int = 0, failed: int = 0) -> dict[str, int]:
    return {"processed": 0, "blocked_total": blocked, "failed_total": failed, "retry": 0, "failed": 0}


def test_once_reports_outstanding_blocked_delivery_and_exits_nonzero(monkeypatch):
    reports = []
    monkeypatch.setattr(cli, "_call_local_agent_mail_tool", lambda *args: _status(blocked=1))
    monkeypatch.setattr(cli.console, "print_json", lambda *, data: reports.append(data))

    with pytest.raises(typer.Exit) as exc:
        _run_loop(once=True)
    assert exc.value.exit_code == 1
    assert reports[0]["result"]["blocked_total"] == 1


def test_once_rejects_missing_status_and_mcp_tool_error(monkeypatch):
    reports = []
    monkeypatch.setattr(cli, "_call_local_agent_mail_tool", lambda *args: {"processed": 0})
    monkeypatch.setattr(cli.console, "print_json", lambda *, data: reports.append(data))

    with pytest.raises(typer.Exit) as exc:
        _run_loop(once=True)
    assert exc.value.exit_code == 1
    assert "blocked_total" in reports[0]["error"]
    with pytest.raises(RuntimeError, match="tool error"):
        cli._parse_bridge_mcp_response('{"result":{"isError":true,"content":[]}}')


def test_loop_reports_blocked_state_once_and_reports_recovery(monkeypatch):
    reports = []
    responses = iter((_status(blocked=1), _status(blocked=1), _status()))
    monkeypatch.setattr(cli, "_call_local_agent_mail_tool", lambda *args: next(responses))
    monkeypatch.setattr(cli.console, "print_json", lambda *, data: reports.append(data))
    sleeps = 0

    class StopLoop(Exception):
        pass

    def sleep(_seconds):
        nonlocal sleeps
        sleeps += 1
        if sleeps == 3:
            raise StopLoop

    monkeypatch.setattr(cli.time, "sleep", sleep)
    with pytest.raises(StopLoop):
        _run_loop(once=False)
    assert [entry["result"]["blocked_total"] for entry in reports] == [1, 0]
