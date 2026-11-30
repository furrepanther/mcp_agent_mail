"""Successor lock ownership must survive cleanup of the previous owner."""

from __future__ import annotations

import asyncio
import functools
import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from filelock import SoftFileLock, Timeout as FileLockTimeout

from mcp_agent_mail import storage


@pytest.mark.asyncio
async def test_release_cleanup_preserves_successor_lock_path(tmp_path, monkeypatch):
    lock_path = tmp_path / ".successor.lock"
    current = storage.AsyncFileLock(lock_path, timeout_seconds=1)
    successor = storage.AsyncFileLock(lock_path, timeout_seconds=1)
    acquire_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lock-owner-a")
    release_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lock-owner-b")
    loop = asyncio.get_running_loop()

    async def transfer(func, /, *args, **kwargs):
        owner = getattr(func, "__self__", None)
        is_current_acquire = owner is current and func.__name__ == "_try_acquire_guarded"
        pool = acquire_pool if owner is current._lock or is_current_acquire else release_pool

        def invoke():
            result = func(*args, **kwargs)
            if owner is current and func.__name__ == "_release_strict":
                assert successor._try_acquire_guarded()
            return result

        return await loop.run_in_executor(pool, invoke)

    monkeypatch.setattr(storage, "_to_thread", transfer)
    try:
        await current.__aenter__()
        await current.__aexit__(None, None, None)

        assert lock_path.exists(), "cleanup removed the successor owner's lock path"
        metadata = json.loads((lock_path.parent / f"{lock_path.name}.owner.json").read_text(encoding="utf-8"))
        assert metadata["owner_token"] == successor._owner_token
        contender = SoftFileLock(str(lock_path), thread_local=False)
        with pytest.raises(FileLockTimeout):
            await loop.run_in_executor(
                acquire_pool,
                functools.partial(contender.acquire, timeout=0),
            )
    finally:
        if successor._held:
            await loop.run_in_executor(release_pool, successor._release_strict)
            await loop.run_in_executor(release_pool, successor._remove_owned_metadata)
        acquire_pool.shutdown(wait=True)
        release_pool.shutdown(wait=True)
