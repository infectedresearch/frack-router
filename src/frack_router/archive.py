"""Move old rollouts out of the hot database without discarding them.

The hot SQLite file is what the router queries. Training data lives on after
a move: each archived row is copied into a monthly archive database and
checked before it is removed from the hot file. The jsonl capture is untouched.
"""
from __future__ import annotations

import asyncio
import logging
import os
import sqlite3
import time
from pathlib import Path

from .db import SCHEMA, connect

log = logging.getLogger("frack_router.archive")
_KEEP_DAYS = 7
_TICK_S = 3600.0

_BATCH = 200
_COLUMNS = (
    "rid", "timestamp", "key_id", "key_label", "model", "backend", "upstream_id",
    "stream", "status", "error", "prompt_tokens", "completion_tokens", "cached_tokens",
    "wall_time_s", "request_json", "response_json", "output_text", "thinking_text",
    "usage_json", "client_ip", "user_agent", "session_id", "session_affinity",
    "inbound_json", "upstream_json", "native_json", "requested_model", "route_reason",
    "route_policy_version", "route_candidates_json", "route_attempts_json",
    "route_tier", "route_degraded", "decider_json",
)


async def archive_loop(db_path: Path, stop: asyncio.Event) -> None:
    """Drain aged rollouts a batch at a time. Nobody has to remember to run it."""
    while not stop.is_set():
        try:
            result = await archive_older_than(db_path, days=_KEEP_DAYS, limit=_BATCH)
            if result["moved"]:
                log.info("archived %s rollouts older than %sd", result["moved"], _KEEP_DAYS)
        except Exception:
            log.exception("automatic archive failed")
        try:
            await asyncio.wait_for(stop.wait(), timeout=_TICK_S)
            return
        except TimeoutError:
            continue


def archive_path_for(data_dir: Path, when: float) -> Path:
    stamp = time.strftime("%Y-%m", time.gmtime(when))
    return data_dir / "archive" / f"rollouts-{stamp}.db"


async def archive_older_than(db_path: Path, *, days: int, limit: int | None = None) -> dict[str, int]:
    """Copy then delete. A row is removed from the hot DB only after the copy verifies."""
    cutoff = time.time() - max(1, days) * 86400
    data_dir = db_path.parent
    conn = await connect(db_path)
    moved = 0
    try:
        while limit is None or moved < limit:
            batch_limit = _BATCH if limit is None else min(_BATCH, limit - moved)
            cursor = await conn.execute(
                "SELECT * FROM rollouts WHERE timestamp < ? ORDER BY timestamp LIMIT ?",
                (cutoff, batch_limit),
            )
            rows = [dict(r) for r in await cursor.fetchall()]
            await conn.commit()
            if not rows:
                break
            by_month: dict[Path, list[dict]] = {}
            for row in rows:
                by_month.setdefault(archive_path_for(data_dir, row["timestamp"]), []).append(row)
            for path, group in by_month.items():
                _copy_verified(path, group)
            rids = [row["rid"] for row in rows]
            placeholders = ",".join("?" * len(rids))
            await conn.execute(
                f"DELETE FROM rollouts WHERE rid IN ({placeholders}) AND timestamp < ?",
                (*rids, cutoff),
            )
            await conn.commit()
            moved += len(rows)
    finally:
        await conn.close()
    return {"moved": moved, "cutoff": int(cutoff)}


def _copy_verified(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o2770)
    except OSError:
        pass
    raw = sqlite3.connect(path)
    try:
        os.chmod(path, 0o660)
    except OSError:
        pass
    try:
        raw.executescript(SCHEMA)
        raw.execute("PRAGMA busy_timeout=30000")
        have = {row[1] for row in raw.execute("PRAGMA table_info(rollouts)")}
        for col in ("route_tier", "route_degraded", "decider_json"):
            if col not in have:
                raw.execute(f"ALTER TABLE rollouts ADD COLUMN {col} TEXT")
        cols = ", ".join(_COLUMNS)
        marks = ", ".join("?" * len(_COLUMNS))
        raw.executemany(
            f"INSERT OR IGNORE INTO rollouts ({cols}) VALUES ({marks})",
            [tuple(row.get(col) for col in _COLUMNS) for row in rows],
        )
        raw.commit()
        rids = [row["rid"] for row in rows]
        found = {
            item[0]
            for item in raw.execute(
                f"SELECT rid FROM rollouts WHERE rid IN ({','.join('?' * len(rids))})",
                rids,
            )
        }
        missing = [rid for rid in rids if rid not in found]
        if missing:
            raise RuntimeError(f"archive verify failed, missing {missing[:3]}")
    finally:
        raw.close()
