from __future__ import annotations

import gzip
import json
import os
import time
from pathlib import Path

import pytest

from frack_router.db import connect
from frack_router.rollouts_rotate import (
    cold_monthly_archives,
    pending_outbox_count,
    rotate_live_rollouts,
    should_rotate,
    verify_concatenated_gzip,
)


def _write_members(path: Path, lines: list[str]) -> None:
    with path.open("wb") as handle:
        for line in lines:
            handle.write(gzip.compress((line + "\n").encode("utf-8"), compresslevel=6, mtime=0))


@pytest.mark.asyncio
async def test_rotate_seals_and_resets_live_file(tmp_path: Path):
    from frack_router.rollouts_rotate import cut_live_rollouts, finalize_sealed_rollouts

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    db = data_dir / "frack.db"
    conn = await connect(db)
    await conn.close()

    live = data_dir / "rollouts.jsonl.gz"
    _write_members(live, ['{"rid":"a"}', '{"rid":"b"}'])
    before = live.read_bytes()

    cut = cut_live_rollouts(data_dir, db_path=db, stamp="2026-10-04")
    assert cut.source_bytes == len(before)
    assert cut.sealed_path.read_bytes() == before
    assert live.exists() and live.stat().st_size == 0
    assert (cut.sealed_dir / "CUT_PENDING").is_file()
    assert not cut.complete_path.exists()

    result = finalize_sealed_rollouts(cut.sealed_dir)
    assert result.members == 2
    assert result.complete_path.is_file()
    assert not (cut.sealed_dir / "CUT_PENDING").exists()
    manifest = json.loads(result.manifest_path.read_text())
    assert manifest["members"] == 2
    assert manifest["source_sha256"] == result.source_sha256
    assert pending_outbox_count(db) == 0

    # In-process helper still works for tests / manual use.
    live.write_bytes(before)
    full = rotate_live_rollouts(data_dir, db_path=db, stamp="2026-10-04b", finalize=True)
    assert full.members == 2 and full.complete_path.is_file()


@pytest.mark.asyncio
async def test_rotate_refuses_pending_outbox(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    db = data_dir / "frack.db"
    conn = await connect(db)
    await conn.execute(
        "INSERT INTO persistence_outbox "
        "(rid,archive_required,archive_done,access_done,created_at) VALUES ('x',1,0,0,?)",
        (time.time(),),
    )
    await conn.commit()
    await conn.close()
    live = data_dir / "rollouts.jsonl.gz"
    _write_members(live, ['{"rid":"a"}'])
    with pytest.raises(RuntimeError, match="pending"):
        rotate_live_rollouts(data_dir, db_path=db, stamp="2026-10-04")
    assert live.exists() and live.stat().st_size > 0


def test_verify_concatenated_gzip_rejects_truncation(tmp_path: Path):
    path = tmp_path / "bad.jsonl.gz"
    payload = gzip.compress(b'{"rid":"a"}\n', compresslevel=6, mtime=0)
    path.write_bytes(payload[:-4])
    with pytest.raises(RuntimeError, match="truncated|corrupt"):
        verify_concatenated_gzip(path)


def test_should_rotate_by_size_and_age(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    live = data_dir / "rollouts.jsonl.gz"
    live.write_bytes(b"x" * 100)
    due, reason = should_rotate(
        data_dir, size_threshold_bytes=50, max_age_seconds=10_000, force=False
    )
    assert due and "size" in reason
    live.write_bytes(b"x")
    old = time.time() - 100
    os.utime(live, (old, old))
    due, reason = should_rotate(
        data_dir, size_threshold_bytes=10_000, max_age_seconds=10, force=False
    )
    assert due and "age" in reason
    due, reason = should_rotate(
        data_dir, size_threshold_bytes=10_000, max_age_seconds=10_000, force=False
    )
    assert not due


def test_cold_monthly_archives(tmp_path: Path):
    from datetime import datetime, timezone

    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "rollouts-2026-09.db").write_bytes(b"x")
    (archive / "rollouts-2099-01.db").write_bytes(b"x")
    # Keep window 7d; September 2026 ends 2026-10-01 UTC, so by 2026-10-09 it is cold.
    now = datetime(2026, 10, 10, tzinfo=timezone.utc).timestamp()
    cold = cold_monthly_archives(tmp_path, keep_days=7, now=now)
    assert [p.name for p in cold] == ["rollouts-2026-09.db"]
