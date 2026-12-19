from __future__ import annotations

import asyncio
import gzip
import json
import sqlite3
import time

import pytest

from frack_router.db import connect
from frack_router.keys import create_key
from frack_router.persistence import PersistenceRecord, PersistenceWriter, QuotaExceeded


def _record(
    rid: str = "persist-1",
    *,
    status: int | None = 200,
    key_id: int = 7,
) -> PersistenceRecord:
    return PersistenceRecord(
        rid=rid,
        timestamp=time.time(),
        key_id=key_id,
        key_label="training",
        model="gpt-5.6-sol",
        backend="openai",
        upstream_id="gpt-5.6-sol",
        stream=True,
        status=status,
        error=None,
        prompt_tokens=11,
        completion_tokens=13,
        cached_tokens=3,
        wall_time_s=1.25,
        request={"messages": [{"role": "user", "content": "preserve me"}]},
        response={"choices": [{"message": {"content": "preserved"}}]},
        output_text="preserved",
        thinking_text="reasoning",
        usage={"prompt_tokens": 11, "completion_tokens": 13},
        inbound={"model": "auto", "messages": [{"role": "user", "content": "preserve me"}]},
        upstream_request={"model": "gpt-5.6-sol"},
        native={"events": [{"type": "response.completed"}]},
        session_id="session-1",
        session_affinity="session-1",
        client_ip="127.0.0.1",
        user_agent="test",
        requested_model="auto",
        full_rollout_jsonl=True,
        route_reason="easy_read_prompt",
        route_policy_version="auto-test.1",
        route_candidates=("gpt-5.6-sol", "qwen3.8-27b"),
        route_attempts=(
            {
                "attempt": 1,
                "model": "gpt-5.6-sol",
                "backend": "openai",
                "status": status,
            },
        ),
    )


@pytest.mark.asyncio
async def test_legacy_reservation_schema_migrates_as_expired(tmp_path):
    db_path = tmp_path / "frack.db"
    raw = sqlite3.connect(db_path)
    raw.execute(
        "CREATE TABLE quota_reservations (rid TEXT PRIMARY KEY,key_id INTEGER NOT NULL,"
        "day TEXT NOT NULL,tokens INTEGER NOT NULL,created_at REAL NOT NULL)"
    )
    raw.execute(
        "INSERT INTO quota_reservations VALUES ('legacy',1,'2026-09-18',10,1)"
    )
    raw.commit()
    raw.close()
    conn = await connect(db_path)
    try:
        columns = {
            row[1] for row in await (await conn.execute("PRAGMA table_info(quota_reservations)")).fetchall()
        }
        assert {"owner_id", "lease_expires_at"} <= columns
        row = await (
            await conn.execute(
                "SELECT owner_id,lease_expires_at FROM quota_reservations WHERE rid='legacy'"
            )
        ).fetchone()
        assert tuple(row) == ("legacy", 0)
    finally:
        await conn.close()


async def _counts(db_path):
    conn = await connect(db_path)
    try:
        result = {}
        for table in ("rollouts", "usage_daily", "global_usage_daily", "traffic_daily", "episodes", "persistence_outbox"):
            cur = await conn.execute(f"SELECT COUNT(*) FROM {table}")  # noqa: S608
            result[table] = int((await cur.fetchone())[0])
        return result
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_writer_commits_rollout_usage_episode_and_archive(tmp_path):
    writer = PersistenceWriter(
        tmp_path / "frack.db",
        tmp_path / "rollouts.jsonl.gz",
        tmp_path / "access.jsonl",
        queue_size=2,
    )
    await writer.start()
    await writer.submit(_record())
    await writer.close()

    counts = await _counts(tmp_path / "frack.db")
    assert counts == {
        "rollouts": 1,
        "usage_daily": 1,
        "global_usage_daily": 1,
        "traffic_daily": 1,
        "episodes": 1,
        "persistence_outbox": 0,
    }
    with gzip.open(tmp_path / "rollouts.jsonl.gz", "rt", encoding="utf-8") as archive:
        row = json.loads(archive.readline())
    assert row["rid"] == "persist-1"
    assert row["inbound"]["model"] == "auto"
    assert row["route_reason"] == "easy_read_prompt"
    assert row["route_policy_version"] == "auto-test.1"
    assert row["route_candidates"] == ["gpt-5.6-sol", "qwen3.8-27b"]
    assert row["route_attempts"][0]["backend"] == "openai"


@pytest.mark.asyncio
async def test_writer_rolls_back_all_database_effects(monkeypatch, tmp_path):
    async def fail_episode(*args, **kwargs):
        raise RuntimeError("episode failed")

    monkeypatch.setattr("frack_router.persistence.note_episode_tx", fail_episode)
    writer = PersistenceWriter(
        tmp_path / "frack.db",
        tmp_path / "rollouts.jsonl.gz",
        tmp_path / "access.jsonl",
    )
    await writer.start()
    with pytest.raises(RuntimeError, match="episode failed"):
        await writer.submit(_record())
    await writer.close()

    assert await _counts(tmp_path / "frack.db") == {
        "rollouts": 0,
        "usage_daily": 0,
        "global_usage_daily": 0,
        "traffic_daily": 0,
        "episodes": 0,
        "persistence_outbox": 0,
    }


@pytest.mark.asyncio
async def test_archive_failure_recovers_from_outbox_after_restart(tmp_path):
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory")
    db_path = tmp_path / "frack.db"
    access_path = tmp_path / "access.jsonl"
    archive_path = blocked / "rollouts.jsonl.gz"

    writer = PersistenceWriter(db_path, archive_path, access_path)
    await writer.start()
    await writer.submit(_record())
    await writer.close()
    counts = await _counts(db_path)
    assert counts["rollouts"] == 1
    assert counts["usage_daily"] == 1
    assert counts["persistence_outbox"] == 1

    blocked.unlink()
    blocked.mkdir()
    recovery = PersistenceWriter(db_path, archive_path, access_path)
    await recovery.start()
    await recovery.close()

    assert (await _counts(db_path))["persistence_outbox"] == 0
    with gzip.open(archive_path, "rt", encoding="utf-8") as archive:
        assert [json.loads(line)["rid"] for line in archive] == ["persist-1"]


@pytest.mark.asyncio
async def test_close_drains_all_accepted_records(tmp_path):
    writer = PersistenceWriter(
        tmp_path / "frack.db",
        tmp_path / "rollouts.jsonl.gz",
        tmp_path / "access.jsonl",
        queue_size=1,
    )
    await writer.start()
    await asyncio.gather(*(writer.submit(_record(f"persist-{i}")) for i in range(5)))
    await writer.close()
    counts = await _counts(tmp_path / "frack.db")
    assert counts["rollouts"] == 5
    assert counts["usage_daily"] == 1
    assert counts["persistence_outbox"] == 0


@pytest.mark.asyncio
async def test_concurrent_key_reservations_admit_only_what_fits(tmp_path):
    db_path = tmp_path / "frack.db"
    writer = PersistenceWriter(db_path, tmp_path / "rollouts.jsonl.gz", tmp_path / "access.jsonl")
    await writer.start()
    conn = await connect(db_path)
    try:
        _, key = await create_key(conn, label="tight", daily_token_cap=100)
        results = await asyncio.gather(
            *(
                writer.reserve(
                    rid=f"reserve-{i}",
                    key_id=key.id,
                    prompt_tokens=10,
                    max_completion_tokens=90,
                    default_key_cap=0,
                    default_global_cap=0,
                )
                for i in range(8)
            ),
            return_exceptions=True,
        )
        admitted = [i for i, result in enumerate(results) if result == 90]
        assert len(admitted) == 1
        assert sum(isinstance(result, QuotaExceeded) for result in results) == 7

        rid = f"reserve-{admitted[0]}"
        await writer.submit(_record(rid, key_id=key.id))
        cur = await conn.execute("SELECT COUNT(*) FROM quota_reservations")
        assert int((await cur.fetchone())[0]) == 0
        cur = await conn.execute(
            "SELECT prompt_tokens + completion_tokens FROM usage_daily WHERE key_id=?",
            (key.id,),
        )
        assert int((await cur.fetchone())[0]) == 24

        # Reconciliation released the unused 76-token completion allowance.
        assert await writer.reserve(
            rid="after-reconcile",
            key_id=key.id,
            prompt_tokens=10,
            max_completion_tokens=90,
            default_key_cap=0,
            default_global_cap=0,
        ) == 66
    finally:
        await conn.close()
        await writer.close()


@pytest.mark.asyncio
async def test_keys_for_the_same_account_share_one_daily_cap(tmp_path):
    db_path = tmp_path / "frack.db"
    writer = PersistenceWriter(db_path, tmp_path / "rollouts.jsonl.gz", tmp_path / "access.jsonl")
    await writer.start()
    conn = await connect(db_path)
    try:
        _, first = await create_key(conn, label="laptop", auth_user_id=7, daily_token_cap=100)
        _, second = await create_key(conn, label="desktop", auth_user_id=7, daily_token_cap=100)
        _, other = await create_key(conn, label="someone", auth_user_id=8, daily_token_cap=100)
        assert await writer.reserve(
            rid="acct-a", key_id=first.id, prompt_tokens=60, max_completion_tokens=40,
            default_key_cap=0, default_global_cap=0,
        ) == 40
        with pytest.raises(QuotaExceeded):
            await writer.reserve(
                rid="acct-b", key_id=second.id, prompt_tokens=10, max_completion_tokens=40,
                default_key_cap=0, default_global_cap=0,
            )
        assert await writer.reserve(
            rid="other", key_id=other.id, prompt_tokens=60, max_completion_tokens=40,
            default_key_cap=0, default_global_cap=0,
        ) == 40
    finally:
        await conn.close()
        await writer.close()


@pytest.mark.asyncio
async def test_concurrent_keys_share_one_atomic_global_budget(tmp_path):
    db_path = tmp_path / "frack.db"
    writer = PersistenceWriter(db_path, tmp_path / "rollouts.jsonl.gz", tmp_path / "access.jsonl")
    await writer.start()
    conn = await connect(db_path)
    try:
        keys = [(await create_key(conn, label=f"key-{i}"))[1] for i in range(6)]
        results = await asyncio.gather(
            *(
                writer.reserve(
                    rid=f"global-{i}",
                    key_id=key.id,
                    prompt_tokens=10,
                    max_completion_tokens=90,
                    default_key_cap=0,
                    default_global_cap=100,
                )
                for i, key in enumerate(keys)
            ),
            return_exceptions=True,
        )
        assert sum(result == 90 for result in results) == 1
        rejected = [result for result in results if isinstance(result, QuotaExceeded)]
        assert len(rejected) == 5
        assert all(result.scope == "global" for result in rejected)
    finally:
        await conn.close()
        await writer.close()


@pytest.mark.asyncio
async def test_two_writers_do_not_over_admit_one_key(tmp_path):
    db_path = tmp_path / "frack.db"
    conn = await connect(db_path)
    _, key = await create_key(conn, label="shared", daily_token_cap=100)
    await conn.close()
    writers = [
        PersistenceWriter(db_path, tmp_path / f"rollouts-{i}.jsonl.gz", tmp_path / f"access-{i}.jsonl")
        for i in range(2)
    ]
    for writer in writers:
        await writer.start()
    try:
        results = await asyncio.gather(
            *(
                writer.reserve(
                    rid=f"multi-{i}",
                    key_id=key.id,
                    prompt_tokens=10,
                    max_completion_tokens=90,
                    default_key_cap=0,
                    default_global_cap=0,
                )
                for i, writer in enumerate(writers)
            ),
            return_exceptions=True,
        )
        assert sum(result == 90 for result in results) == 1
        assert sum(isinstance(result, QuotaExceeded) for result in results) == 1
    finally:
        for writer in writers:
            await writer.close()


@pytest.mark.asyncio
async def test_writer_recovers_after_sqlite_lock_error(tmp_path):
    db_path = tmp_path / "frack.db"
    conn = await connect(db_path)
    _, key = await create_key(conn, label="locked", daily_token_cap=100)
    await conn.close()
    writer = PersistenceWriter(db_path, tmp_path / "rollouts.jsonl.gz", tmp_path / "access.jsonl")
    await writer.start()
    assert writer._conn is not None
    await writer._conn.execute("PRAGMA busy_timeout=1")
    locker = await connect(db_path)
    try:
        await locker.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            await writer.reserve(
                rid="locked",
                key_id=key.id,
                prompt_tokens=10,
                max_completion_tokens=90,
                default_key_cap=0,
                default_global_cap=0,
            )
        await locker.rollback()
        assert await writer.reserve(
            rid="recovered",
            key_id=key.id,
            prompt_tokens=10,
            max_completion_tokens=90,
            default_key_cap=0,
            default_global_cap=0,
        ) == 90
    finally:
        if locker.in_transaction:
            await locker.rollback()
        await locker.close()
        await writer.close()


@pytest.mark.asyncio
async def test_queue_backpressure_and_close_drain_in_order(monkeypatch, tmp_path):
    writer = PersistenceWriter(
        tmp_path / "frack.db",
        tmp_path / "rollouts.jsonl.gz",
        tmp_path / "access.jsonl",
        queue_size=1,
    )
    await writer.start()
    original = writer._commit
    entered = asyncio.Event()
    release = asyncio.Event()
    order = []

    async def gated(record):
        if not entered.is_set():
            entered.set()
            await release.wait()
        order.append(record.rid)
        await original(record)

    monkeypatch.setattr(writer, "_commit", gated)
    first = asyncio.create_task(writer.submit(_record("pressure-1")))
    await entered.wait()
    second = asyncio.create_task(writer.submit(_record("pressure-2")))
    await asyncio.sleep(0)
    third = asyncio.create_task(writer.submit(_record("pressure-3")))
    await asyncio.sleep(0)
    assert not third.done()
    release.set()
    await asyncio.gather(first, second, third)
    await writer.close()
    assert order == ["pressure-1", "pressure-2", "pressure-3"]


@pytest.mark.asyncio
async def test_archive_full_write_failure_recovers_exactly_once(monkeypatch, tmp_path):
    archive = tmp_path / "rollouts.jsonl.gz"
    writer = PersistenceWriter(tmp_path / "frack.db", archive, tmp_path / "access.jsonl")
    await writer.start()
    original = writer._append_at
    failed = False

    def fail_after_write(path, offset, payload):
        nonlocal failed
        original(path, offset, payload)
        if path == archive and not failed:
            failed = True
            raise OSError("crash after write")

    monkeypatch.setattr(writer, "_append_at", fail_after_write)
    await writer.submit(_record("crash-window"))
    await writer.close()
    with gzip.open(archive, "rt", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    assert [row["rid"] for row in rows] == ["crash-window"]
    assert (await _counts(tmp_path / "frack.db"))["persistence_outbox"] == 0


@pytest.mark.asyncio
async def test_persistence_load_burst_is_lossless(tmp_path):
    archive = tmp_path / "rollouts.jsonl.gz"
    writer = PersistenceWriter(
        tmp_path / "frack.db",
        archive,
        tmp_path / "access.jsonl",
        queue_size=4,
    )
    await writer.start()
    total = 64
    await asyncio.gather(*(writer.submit(_record(f"load-{i}")) for i in range(total)))
    await writer.close()
    counts = await _counts(tmp_path / "frack.db")
    assert counts["rollouts"] == total
    assert counts["persistence_outbox"] == 0
    conn = await connect(tmp_path / "frack.db")
    try:
        row = await (
            await conn.execute("SELECT requests FROM usage_daily WHERE key_id=7")
        ).fetchone()
        assert int(row[0]) == total
    finally:
        await conn.close()
    with gzip.open(archive, "rt", encoding="utf-8") as handle:
        rids = [json.loads(line)["rid"] for line in handle]
    assert len(rids) == total
    assert len(set(rids)) == total


@pytest.mark.asyncio
async def test_quota_lease_renews_and_never_resurrects(tmp_path):
    now = [0.0]
    db_path = tmp_path / "frack.db"
    writer = PersistenceWriter(
        db_path,
        tmp_path / "rollouts.jsonl.gz",
        tmp_path / "access.jsonl",
        lease_duration=120,
        renew_interval=3600,
        clock=lambda: now[0],
    )
    await writer.start()
    conn = await connect(db_path)
    try:
        _, key = await create_key(conn, label="lease", daily_token_cap=100)
        assert await writer.reserve(
            rid="leased",
            key_id=key.id,
            prompt_tokens=10,
            max_completion_tokens=90,
            default_key_cap=0,
            default_global_cap=0,
        ) == 90
        row = await (
            await conn.execute(
                "SELECT owner_id,lease_expires_at FROM quota_reservations WHERE rid='leased'"
            )
        ).fetchone()
        assert row["owner_id"] == writer.owner_id
        assert row["lease_expires_at"] == 120

        now[0] = 30
        await writer._renew_once()
        row = await (
            await conn.execute(
                "SELECT lease_expires_at FROM quota_reservations WHERE rid='leased'"
            )
        ).fetchone()
        assert row[0] == 150

        now[0] = 151
        await writer._renew_once()
        assert not await (
            await conn.execute("SELECT 1 FROM quota_reservations WHERE rid='leased'")
        ).fetchone()
        assert "leased" not in writer._active_leases
    finally:
        await conn.close()
        await writer.close()


@pytest.mark.asyncio
async def test_foreign_lease_blocks_until_atomic_expiry_recovery(tmp_path):
    now = [0.0]
    db_path = tmp_path / "frack.db"
    conn = await connect(db_path)
    _, key = await create_key(conn, label="restart", daily_token_cap=100)
    await conn.close()

    def make_writer(name):
        return PersistenceWriter(
            db_path,
            tmp_path / f"{name}.jsonl.gz",
            tmp_path / f"{name}.access.jsonl",
            lease_duration=120,
            renew_interval=3600,
            clock=lambda: now[0],
        )

    first = make_writer("first")
    await first.start()
    await first.reserve(
        rid="owner-a",
        key_id=key.id,
        prompt_tokens=10,
        max_completion_tokens=90,
        default_key_cap=0,
        default_global_cap=0,
    )
    await first.close()

    second = make_writer("second")
    await second.start()
    try:
        assert second.owner_id != first.owner_id
        with pytest.raises(QuotaExceeded):
            await second.reserve(
                rid="owner-b-early",
                key_id=key.id,
                prompt_tokens=10,
                max_completion_tokens=90,
                default_key_cap=0,
                default_global_cap=0,
            )
        now[0] = 121
        assert await second.reserve(
            rid="owner-b-recovered",
            key_id=key.id,
            prompt_tokens=10,
            max_completion_tokens=90,
            default_key_cap=0,
            default_global_cap=0,
        ) == 90
        check = await connect(db_path)
        try:
            rows = await (
                await check.execute("SELECT rid,owner_id FROM quota_reservations")
            ).fetchall()
            assert [(row["rid"], row["owner_id"]) for row in rows] == [
                ("owner-b-recovered", second.owner_id)
            ]
        finally:
            await check.close()
    finally:
        await second.close()
