"""Regression coverage for AsyncFileLock's executor-thread lifecycle."""

from __future__ import annotations

import asyncio
import functools
from concurrent.futures import ThreadPoolExecutor

import pytest

from mcp_agent_mail import storage


@pytest.mark.asyncio
async def test_async_file_lock_closes_fd_when_release_hops_threads(tmp_path, monkeypatch):
    lock = storage.AsyncFileLock(tmp_path / ".cross-thread.lock", timeout_seconds=1)
    acquire_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lock-acquire")
    release_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lock-release")
    loop = asyncio.get_running_loop()

    async def on_distinct_threads(func, /, *args, **kwargs):
        owner = getattr(func, "__self__", None)
        is_lock_acquire = owner is lock and func.__name__ == "_try_acquire_guarded"
        pool = acquire_pool if owner is lock._lock or is_lock_acquire else release_pool
        call = functools.partial(func, *args, **kwargs)
        return await loop.run_in_executor(pool, call)

    monkeypatch.setattr(storage, "_to_thread", on_distinct_threads)
    try:
        await lock.__aenter__()
        acquired_fd = await loop.run_in_executor(acquire_pool, lambda: lock._lock._context.lock_file_fd)
        assert acquired_fd is not None

        await lock.__aexit__(None, None, None)
        remaining_fd = await loop.run_in_executor(acquire_pool, lambda: lock._lock._context.lock_file_fd)
        if remaining_fd is not None:
            # Keep a failing regression test from polluting subsequent tests.
            await loop.run_in_executor(acquire_pool, lock._force_close_fd)
        assert remaining_fd is None, "release on another thread leaked the acquired FD"
        assert not lock._path.exists()
    finally:
        acquire_pool.shutdown(wait=True)
        release_pool.shutdown(wait=True)
