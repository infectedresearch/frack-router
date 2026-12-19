from __future__ import annotations

import json

import pytest

from frack_router.capture_codec import decode_text
from frack_router.db import connect
from frack_router.migrate_captures import migrate_legacy_captures


@pytest.mark.asyncio
async def test_migration_losslessly_compresses_legacy_text(tmp_path):
    conn = await connect(tmp_path / "frack.db")
    try:
        values = {
            "request_json": json.dumps({"messages": [{"content": "x" * 100_000 + "-☃"}]}, ensure_ascii=False),
            "response_json": json.dumps({"answer": "y" * 50_000}),
            "output_text": "output-☃" * 1000,
            "thinking_text": "reasoning" * 1000,
            "inbound_json": json.dumps({"model": "auto"}),
            "upstream_json": json.dumps({"model": "gpt-5.6-sol"}),
            "native_json": json.dumps({"events": [{"delta": "z" * 1000}]}),
        }
        await conn.execute(
            "INSERT INTO rollouts (rid,timestamp,stream,request_json,response_json,output_text,"
            "thinking_text,inbound_json,upstream_json,native_json) VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("legacy", 1.0, 0, *values.values()),
        )
        await conn.commit()

        summary = await migrate_legacy_captures(conn, batch_size=1)
        assert summary["migrated"] == 1
        assert summary["remaining"] == 0
        assert summary["stored_bytes"] < summary["raw_bytes"]

        cursor = await conn.execute("SELECT * FROM rollouts WHERE rid='legacy'")
        row = await cursor.fetchone()
        for field, expected in values.items():
            assert isinstance(row[field], bytes)
            assert decode_text(row[field]) == expected

        second = await migrate_legacy_captures(conn)
        assert second["migrated"] == 0
    finally:
        await conn.close()
