import sqlite3
import time
from dataclasses import replace
from datetime import datetime, timezone

import httpx
import pytest
from fastapi.testclient import TestClient

from frack_router.app import create_app
from frack_router.archive import archive_older_than
from frack_router.db import connect
from frack_router.keys import reset_global_daily_usage
from frack_router.persistence import PersistenceWriter
from frack_router.traffic import report
from tests.conftest import make_settings
from tests.test_persistence import _record


@pytest.mark.asyncio
async def test_traffic_survives_quota_reset_and_archiving(tmp_path):
    db_path = tmp_path / "frack.db"
    writer = PersistenceWriter(db_path, tmp_path / "captures.gz", tmp_path / "access.jsonl")
    await writer.start()
    old = time.time() - 10 * 86400
    await writer.submit(replace(_record("old"), timestamp=old))
    await writer.submit(_record("today"))
    await writer.close()

    conn = await connect(db_path)
    try:
        before = await report(conn, days=0)
        assert before["lifetime"]["total_tokens"] == 48
        assert before["lifetime"]["requests"] == 2
        assert before["lifetime"]["since"] == datetime.fromtimestamp(old, timezone.utc).date().isoformat()
        assert before["series"][-1]["total_tokens"] == 24
        assert before["series"][-2]["total_tokens"] == 0

        await reset_global_daily_usage(conn)
        assert (await report(conn, days=0)) == before
    finally:
        await conn.close()
    assert (await archive_older_than(db_path, days=7))["moved"] == 1
    conn = await connect(db_path)
    try:
        assert (await report(conn, days=0)) == before
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_traffic_backfill_is_idempotent(tmp_path):
    db_path = tmp_path / "frack.db"
    with sqlite3.connect(db_path) as raw:
        raw.execute(
            "CREATE TABLE global_usage_daily (day TEXT PRIMARY KEY, "
            "prompt_tokens INTEGER NOT NULL, completion_tokens INTEGER NOT NULL, "
            "requests INTEGER NOT NULL)"
        )
        raw.execute("INSERT INTO global_usage_daily VALUES ('2026-09-10', 100, 7, 2)")
    for _ in range(2):
        conn = await connect(db_path)
        try:
            stats = await report(conn, days=0)
            assert stats["lifetime"]["total_tokens"] == 107
            assert stats["lifetime"]["requests"] == 2
        finally:
            await conn.close()


def test_traffic_endpoint_is_admin_only_and_bounds_chart_range(tmp_path):
    settings = make_settings(tmp_path)
    with TestClient(create_app(settings, transport=httpx.MockTransport(
        lambda _: httpx.Response(200, json={})
    ))) as client:
        assert client.get("/admin/traffic").status_code == 401
        headers = {"X-Admin-Token": "admin-secret"}
        today = datetime.now(timezone.utc).date().isoformat()
        body = client.get("/admin/traffic?days=30", headers=headers).json()
        assert body["lifetime"]["total_tokens"] == 0
        assert len(body["series"]) == 30
        assert body["series"][-1]["day"] == today
        assert len(client.get("/admin/traffic?days=90", headers=headers).json()["series"]) == 90
        assert client.get("/admin/traffic?days=42", headers=headers).status_code == 400
