from __future__ import annotations

import json
import os
import secrets
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from mcp_agent_mail import config
from mcp_agent_mail.storage import AsyncFileLock, collect_lock_status


def _write_lock_owner(
    lock_path: Path,
    pid: int,
    *,
    age_seconds: float,
    host: str | None = None,
) -> Path:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    owner_token = secrets.token_hex(16)
    lock_path.write_text(owner_token, encoding="ascii")
    metadata_path = lock_path.parent / f"{lock_path.name}.owner.json"
    metadata_path.write_text(
        json.dumps(
            {
                "pid": pid,
                "host": host or socket.gethostname(),
                "owner_token": owner_token,
                "created_ts": time.time() - age_seconds,
            }
        ),
        encoding="utf-8",
    )
    return metadata_path


def test_old_lock_owned_by_live_process_is_preserved(tmp_path: Path) -> None:
    lock_path = tmp_path / "live.lock"
    metadata_path = _write_lock_owner(lock_path, os.getpid(), age_seconds=3600)
    lock = AsyncFileLock(lock_path, stale_timeout_seconds=1)

    assert lock._cleanup_if_stale() is False
    assert lock_path.exists()
    assert metadata_path.exists()


@pytest.mark.parametrize("metadata", [None, "{invalid json"])
def test_lock_without_verifiable_owner_is_preserved(tmp_path: Path, metadata: str | None) -> None:
    lock_path = tmp_path / "unknown-owner.lock"
    lock_path.touch()
    metadata_path = lock_path.parent / f"{lock_path.name}.owner.json"
    if metadata is not None:
        metadata_path.write_text(metadata, encoding="utf-8")
    lock = AsyncFileLock(lock_path, stale_timeout_seconds=0)

    assert lock._cleanup_if_stale() is False
    assert lock_path.exists()
    assert metadata_path.exists() is (metadata is not None)


def test_legacy_lock_metadata_without_host_or_token_fails_closed(
    tmp_path: Path,
) -> None:
    lock_path = tmp_path / "legacy-lock.lock"
    lock_path.touch()
    metadata_path = lock_path.parent / f"{lock_path.name}.owner.json"
    metadata_path.write_text(
        json.dumps({"pid": 99_999_999, "created_ts": time.time() - 3600}),
        encoding="utf-8",
    )

    assert AsyncFileLock(lock_path)._cleanup_if_stale() is False
    assert lock_path.exists()
    assert metadata_path.exists()


def test_confirmed_dead_owner_is_reclaimed_regardless_of_age(tmp_path: Path) -> None:
    lock_path = tmp_path / "dead-owner.lock"
    metadata_path = _write_lock_owner(lock_path, 99_999_999, age_seconds=0)
    lock = AsyncFileLock(lock_path, stale_timeout_seconds=0)

    assert lock._cleanup_if_stale() is True
    assert not lock_path.exists()
    assert not metadata_path.exists()


def test_lock_from_another_host_is_not_reclaimed_from_local_pid_state(
    tmp_path: Path,
    monkeypatch,
) -> None:
    lock_path = tmp_path / "remote-owner.lock"
    metadata_path = _write_lock_owner(
        lock_path,
        99_999_999,
        age_seconds=3600,
        host="primus-host",
    )
    lock = AsyncFileLock(lock_path, stale_timeout_seconds=1)

    monkeypatch.setattr("mcp_agent_mail.storage.socket.gethostname", lambda: "datacube-host")

    assert lock._cleanup_if_stale() is False
    assert lock_path.exists()
    assert metadata_path.exists()


def test_lock_path_from_successor_generation_is_not_reclaimed(
    tmp_path: Path,
) -> None:
    lock_path = tmp_path / "successor-generation.lock"
    metadata_path = _write_lock_owner(lock_path, 99_999_999, age_seconds=3600)
    old_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    lock_path.write_text("successor-owner-token", encoding="ascii")
    lock = AsyncFileLock(lock_path, stale_timeout_seconds=1)

    assert lock._cleanup_if_stale() is False
    assert lock_path.read_text(encoding="ascii") == "successor-owner-token"
    assert json.loads(metadata_path.read_text(encoding="utf-8")) == old_metadata


def test_competing_reclaimers_do_not_remove_successor_lock(tmp_path: Path) -> None:
    lock_path = tmp_path / "competing-reclaimers.lock"
    _write_lock_owner(lock_path, 99_999_999, age_seconds=3600)
    reclaimers = [AsyncFileLock(lock_path) for _ in range(2)]

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda lock: lock._cleanup_if_stale(), reclaimers))

    assert sorted(results) == [False, True]
    assert not lock_path.exists()


def test_lock_status_reports_long_live_owner_without_marking_stale(
    isolated_env,
) -> None:
    settings = config.get_settings()
    lock_path = Path(settings.storage.root) / "projects" / "live" / ".archive.lock"
    _write_lock_owner(lock_path, os.getpid(), age_seconds=3600)

    status = collect_lock_status(settings)
    entry = next(item for item in status["locks"] if item["path"] == str(lock_path))

    assert entry["owner_state"] == "alive"
    assert entry["owner_generation_matches"] is True
    assert entry["age_threshold_exceeded"] is True
    assert entry["stale_suspected"] is False
    assert status["summary"]["active"] == 1
    assert status["summary"]["stale"] == 0
    assert status["summary"]["long_running"] == 1


def test_lock_status_reports_remote_owner_without_local_pid_probe(
    isolated_env,
    monkeypatch,
) -> None:
    settings = config.get_settings()
    lock_path = Path(settings.storage.root) / "projects" / "remote" / ".archive.lock"
    _write_lock_owner(lock_path, 99_999_999, age_seconds=3600, host="primus-host")
    monkeypatch.setattr("mcp_agent_mail.storage.socket.gethostname", lambda: "datacube-host")

    status = collect_lock_status(settings)
    entry = next(item for item in status["locks"] if item["path"] == str(lock_path))

    assert entry["owner_state"] == "remote"
    assert entry["owner_generation_matches"] is True
    assert entry["owner_alive"] is False
    assert entry["stale_suspected"] is False
    assert status["summary"]["remote_owner"] == 1
    assert status["summary"]["stale"] == 0


def test_lock_status_reports_legacy_owner_as_unknown(isolated_env) -> None:
    settings = config.get_settings()
    lock_path = Path(settings.storage.root) / "projects" / "legacy" / ".archive.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.touch()
    metadata_path = lock_path.parent / f"{lock_path.name}.owner.json"
    metadata_path.write_text(
        json.dumps({"pid": 99_999_999, "created_ts": time.time() - 3600}),
        encoding="utf-8",
    )

    status = collect_lock_status(settings)
    entry = next(item for item in status["locks"] if item["path"] == str(lock_path))

    assert entry["owner_state"] == "unknown"
    assert entry["owner_generation_matches"] is False
    assert entry["stale_suspected"] is False
    assert status["summary"]["owner_unknown"] == 1
    assert status["summary"]["stale"] == 0
