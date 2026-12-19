import time

import pytest

from frack_router.archive import archive_older_than
from frack_router.db import connect
from frack_router.efficiency import series, summarize


def test_series_keeps_empty_days():
    now = 1_800_000_000.0
    points = series([{
        "timestamp": now,
        "model": "claude-sonnet-5",
        "status": 200,
        "prompt_tokens": 1_000_000,
        "cached_tokens": 800_000,
        "completion_tokens": 10,
        "usage_json": None,
        "route_reason": "default",
        "route_tier": "workhorse",
    }], hours=48, now=now)
    assert len(points) == 2
    assert points[-1]["requests"] == 1
    assert points[0]["requests"] == 0


def test_summarize_prices_a_cached_turn():
    out = summarize([{
        "model": "claude-sonnet-5",
        "requested_model": "auto",
        "status": 200,
        "prompt_tokens": 1_000_000,
        "cached_tokens": 800_000,
        "completion_tokens": 10,
        "usage_json": None,
        "route_reason": "default",
        "route_tier": "workhorse",
    }])
    assert out["requests"] == 1
    assert out["cache_hit_pct"] == 80.0
    assert out["as_routed_usd"] > 0


@pytest.mark.asyncio
async def test_archive_moves_old_rows_and_keeps_them(tmp_path):
    db = tmp_path / "frack.db"
    conn = await connect(db)
    old = time.time() - 10 * 86400
    await conn.execute(
        "INSERT INTO rollouts (rid, timestamp, stream, request_json, model, status) "
        "VALUES ('old', ?, 0, '{\"messages\":[]}', 'claude-sonnet-5', 200)",
        (old,),
    )
    await conn.execute(
        "INSERT INTO rollouts (rid, timestamp, stream, request_json, model, status) "
        "VALUES ('new', ?, 0, '{\"messages\":[]}', 'claude-sonnet-5', 200)",
        (time.time(),),
    )
    await conn.commit()
    await conn.close()

    result = await archive_older_than(db, days=7)
    assert result["moved"] == 1

    conn = await connect(db)
    left = [row["rid"] for row in await (await conn.execute("SELECT rid FROM rollouts")).fetchall()]
    await conn.close()
    assert left == ["new"]

    import sqlite3
    archives = list((tmp_path / "archive").glob("rollouts-*.db"))
    assert len(archives) == 1
    raw = sqlite3.connect(archives[0])
    assert raw.execute("SELECT rid FROM rollouts").fetchone()[0] == "old"
    raw.close()
