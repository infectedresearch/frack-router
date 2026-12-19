"""Keep the hot database checkpointable.

A long-lived read snapshot stops SQLite from folding the WAL back into the
main file. The router holds that snapshot on the request connection, so quota
writes start failing with "database is locked" and plan headroom goes stale.
"""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import aiosqlite

log = logging.getLogger("frack_router.maintenance")

_INTERVAL_S = 60.0


async def release_and_checkpoint(conn, db_path: Path) -> dict[str, int]:
    """End the shared connection's read snapshot, then fold the WAL."""
    try:
        await conn.commit()
    except Exception:
        log.debug("commit before checkpoint failed", exc_info=True)
    async with aiosqlite.connect(db_path) as check:
        await check.execute("PRAGMA busy_timeout=30000")
        cursor = await check.execute("PRAGMA wal_checkpoint(PASSIVE)")
        row = await cursor.fetchone()
    busy, frames, checkpointed = (row or (1, 0, 0))
    return {
        "busy": int(busy or 0),
        "frames": int(frames or 0),
        "checkpointed": int(checkpointed or 0),
    }


async def checkpoint_loop(conn, db_path: Path, stop: asyncio.Event) -> None:
    while not stop.is_set():
        try:
            await asyncio.wait_for(stop.wait(), timeout=_INTERVAL_S)
            return
        except TimeoutError:
            pass
        try:
            result = await release_and_checkpoint(conn, db_path)
            if result["frames"] > 10_000:
                log.warning(
                    "WAL still has %s frames after checkpoint (busy=%s)",
                    result["frames"], result["busy"],
                )
        except Exception:
            log.exception("WAL checkpoint failed")
