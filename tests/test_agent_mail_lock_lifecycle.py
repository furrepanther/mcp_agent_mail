from __future__ import annotations

import asyncio
import subprocess
import sys
import threading
import time

import pytest
from filelock import FileLock, Timeout

from mcp_agent_mail.storage import AsyncFileLock


@pytest.mark.asyncio
async def test_live_owner_and_missing_metadata_are_never_age_unlinked(tmp_path):
    path = tmp_path / "archive.lock"
    owner = FileLock(str(path))
    owner.acquire(timeout=1)
    contender = AsyncFileLock(path, timeout_seconds=0.2, stale_timeout_seconds=0.01, max_retries=0)

    try:
        # Missing or old owner metadata cannot override the live kernel lock.
        assert contender._cleanup_if_stale() is False
        contender._metadata_path.write_text(
            '{"pid":%d,"created_ts":%f}' % (owner_pid(), time.time() - 10000),
            encoding="utf-8",
        )
        assert contender._cleanup_if_stale() is False
        assert path.exists()
    finally:
        owner.release()


def owner_pid() -> int:
    import os

    return os.getpid()


def test_lock_context_is_shared_across_acquire_and_release_threads(tmp_path):
    lock = AsyncFileLock(tmp_path / "cross-thread-release.lock")
    acquired = threading.Thread(target=lock._acquire_blocking, args=(1,))
    acquired.start()
    acquired.join(timeout=2)
    assert not acquired.is_alive()
    assert lock._held is True

    release_results: list[bool] = []
    released = threading.Thread(target=lambda: release_results.append(lock._release_strict()))
    released.start()
    released.join(timeout=2)
    assert not released.is_alive()
    assert release_results == [True]
    assert lock._lock._context.lock_file_fd is None

    next_owner = FileLock(str(lock._path))
    next_owner.acquire(timeout=1)
    next_owner.release()


@pytest.mark.asyncio
async def test_cancelled_acquire_drains_worker_and_releases_late_acquisition(tmp_path):
    lock_path = tmp_path / "cancelled-acquire.lock"
    holder = FileLock(str(lock_path))
    holder.acquire(timeout=1)
    waiter = AsyncFileLock(lock_path, timeout_seconds=10, max_retries=0)
    task = asyncio.create_task(waiter.__aenter__())

    await asyncio.sleep(0.05)
    task.cancel()
    await asyncio.sleep(0.05)
    assert not task.done(), "cancellation must wait for the blocking acquire worker to reconcile"

    holder.release()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert waiter._held is False
    next_owner = FileLock(str(lock_path))
    next_owner.acquire(timeout=1)
    next_owner.release()


@pytest.mark.asyncio
async def test_cancelled_metadata_write_finishes_before_lock_release(tmp_path, monkeypatch):
    lock = AsyncFileLock(tmp_path / "cancelled-metadata.lock", timeout_seconds=2)
    started = threading.Event()
    finish = threading.Event()
    original_write = lock._write_metadata

    def blocked_write() -> None:
        started.set()
        if not finish.wait(3):
            raise TimeoutError("test did not release metadata writer")
        original_write()

    monkeypatch.setattr(lock, "_write_metadata", blocked_write)
    task = asyncio.create_task(lock.__aenter__())
    assert await asyncio.to_thread(started.wait, 2)
    task.cancel()
    await asyncio.sleep(0.05)
    assert not task.done(), "metadata I/O must finish before cancellation releases the lock"
    finish.set()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert lock._held is False
    next_owner = FileLock(str(lock._path))
    next_owner.acquire(timeout=1)
    next_owner.release()


def test_kernel_lock_recovers_after_process_exit(tmp_path):
    lock_path = tmp_path / "process-recovery.lock"
    script = (
        "from filelock import FileLock; import sys,time; "
        "lock=FileLock(sys.argv[1]); lock.acquire(timeout=1); "
        "print('LOCKED', flush=True); time.sleep(20)"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", script, str(lock_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "LOCKED"
        with pytest.raises(Timeout):
            FileLock(str(lock_path)).acquire(timeout=0.1)
        child.kill()
        child.wait(timeout=3)
        recovered = FileLock(str(lock_path))
        recovered.acquire(timeout=1)
        recovered.release()
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=3)
