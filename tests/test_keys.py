from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import pytest

from frack_router.db import connect
from frack_router.keys import (
    account_budget,
    add_usage,
    assign_key_account,
    create_key,
    daily_usage,
    get_by_raw,
    get_global_daily_token_cap,
    global_daily_usage,
    list_account_quotas,
    list_keys,
    reset_account_daily_usage,
    reset_daily_usage,
    reset_global_daily_usage,
    revoke,
    set_account_daily_token_cap,
    set_daily_token_cap,
    set_global_daily_token_cap,
)


@pytest.mark.asyncio
async def test_create_and_lookup(tmp_path):
    conn = await connect(tmp_path / "frack.db")
    raw, key = await create_key(conn, label="alice", daily_token_cap=1000)
    assert raw.startswith("frk_")
    found = await get_by_raw(conn, raw)
    assert found is not None
    assert found.label == "alice"
    assert found.id == key.id
    await conn.close()


@pytest.mark.asyncio
async def test_revoke(tmp_path):
    conn = await connect(tmp_path / "frack.db")
    raw, key = await create_key(conn, label="bob")
    assert await revoke(conn, key.prefix)
    assert await get_by_raw(conn, raw) is None
    keys = await list_keys(conn)
    assert keys[0].revoked
    await conn.close()


@pytest.mark.asyncio
async def test_explicit_empty_model_allowlist_is_not_unrestricted(tmp_path):
    conn = await connect(tmp_path / "frack.db")
    raw, created = await create_key(conn, label="none", models=[])
    assert created.models == ()
    found = await get_by_raw(conn, raw)
    assert found is not None
    assert found.models == ()
    assert found.public_dict()["models"] == []
    await conn.close()


@pytest.mark.asyncio
async def test_global_usage_and_cap_are_independent_from_key_usage(tmp_path):
    conn = await connect(tmp_path / "frack.db")
    try:
        _, key = await create_key(conn, label="busy")
        await add_usage(conn, key.id, 100, 25)
        assert await daily_usage(conn, key.id) == 125
        assert await global_daily_usage(conn) == 125
        assert await get_global_daily_token_cap(conn, 10_000) == 10_000
        assert await set_global_daily_token_cap(conn, 1_000_000_000) == 1_000_000_000
        assert await get_global_daily_token_cap(conn, 10_000) == 1_000_000_000
        await reset_global_daily_usage(conn)
        assert await global_daily_usage(conn) == 0
        assert await daily_usage(conn, key.id) == 125
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_account_quota_backfills_largest_active_cap_idempotently(tmp_path):
    path = tmp_path / "frack.db"
    legacy = sqlite3.connect(path)
    legacy.executescript(
        "CREATE TABLE api_keys (id INTEGER PRIMARY KEY, key_hash TEXT UNIQUE NOT NULL, "
        "prefix TEXT NOT NULL, label TEXT NOT NULL, auth_user_id INTEGER, "
        "is_admin INTEGER NOT NULL DEFAULT 0, daily_token_cap INTEGER NOT NULL DEFAULT 0, "
        "models_json TEXT, revoked INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL); "
        "INSERT INTO api_keys VALUES (1, 'a', 'a', 'one', 9, 0, 100, NULL, 0, 1); "
        "INSERT INTO api_keys VALUES (2, 'b', 'b', 'two', 9, 0, 400, NULL, 0, 1); "
        "INSERT INTO api_keys VALUES (3, 'c', 'c', 'old', 9, 0, 900, NULL, 1, 1);"
    )
    legacy.commit()
    legacy.close()
    conn = await connect(path)
    try:
        row = await (await conn.execute(
            "SELECT daily_token_cap FROM account_quotas WHERE auth_user_id=9"
        )).fetchone()
        assert row[0] == 400
    finally:
        await conn.close()
    conn = await connect(path)
    try:
        row = await (await conn.execute(
            "SELECT daily_token_cap FROM account_quotas WHERE auth_user_id=9"
        )).fetchone()
        assert row[0] == 400
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_linked_keys_share_authoritative_cap_usage_and_reset(tmp_path):
    conn = await connect(tmp_path / "frack.db")
    try:
        _, first = await create_key(conn, label="laptop", auth_user_id=7, daily_token_cap=100)
        _, second = await create_key(conn, label="desktop", auth_user_id=7, daily_token_cap=999)
        await add_usage(conn, first.id, 40, 10)
        await add_usage(conn, second.id, 20, 5)
        assert await account_budget(conn, first.id, 0) == (100, 75, 0)
        assert await account_budget(conn, second.id, 0) == (100, 75, 0)
        await set_account_daily_token_cap(conn, 7, 120)
        assert (await account_budget(conn, first.id, 0))[0] == 120
        assert await reset_account_daily_usage(conn, 7)
        assert await account_budget(conn, second.id, 0) == (120, 0, 0)
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_legacy_key_routes_translate_linked_accounts_but_not_unlinked(tmp_path):
    conn = await connect(tmp_path / "frack.db")
    try:
        _, linked_a = await create_key(conn, label="a", auth_user_id=7, daily_token_cap=100)
        _, linked_b = await create_key(conn, label="b", auth_user_id=7, daily_token_cap=100)
        _, unlinked = await create_key(conn, label="legacy", daily_token_cap=50)
        await set_daily_token_cap(conn, linked_a.id, 200)
        assert (await account_budget(conn, linked_b.id, 0))[0] == 200
        await set_daily_token_cap(conn, unlinked.id, 75)
        assert (await account_budget(conn, unlinked.id, 0))[0] == 75
        await add_usage(conn, linked_a.id, 10, 0)
        await add_usage(conn, linked_b.id, 20, 0)
        await add_usage(conn, unlinked.id, 30, 0)
        assert await reset_daily_usage(conn, linked_a.id)
        assert (await account_budget(conn, linked_b.id, 0))[1] == 0
        assert await daily_usage(conn, unlinked.id) == 30
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_revoked_linked_key_keeps_account_usage_and_reservations(tmp_path):
    conn = await connect(tmp_path / "frack.db")
    try:
        _, active = await create_key(conn, label="active", auth_user_id=7, daily_token_cap=100)
        _, revoked = await create_key(conn, label="revoked", auth_user_id=7, daily_token_cap=100)
        await add_usage(conn, active.id, 10, 0)
        await add_usage(conn, revoked.id, 90, 0)
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        await conn.execute(
            "INSERT INTO quota_reservations (rid, key_id, day, tokens, created_at, owner_id, lease_expires_at) "
            "VALUES ('revoked-reservation', ?, ?, 20, 0, 'test', ?)",
            (revoked.id, day, 2_000_000_000),
        )
        await conn.commit()
        assert await revoke(conn, str(revoked.id))
        assert (await account_budget(conn, active.id, 0, now=1_000_000_000))[:2] == (100, 100)
        assert (await account_budget(conn, active.id, 0, now=1_000_000_000))[2] == 20
        accounts = await list_account_quotas(conn, 0, now=1_000_000_000)
        assert accounts == [{
            "auth_user_id": 7,
            "daily_token_cap": 100,
            "tokens_today": 100,
            "reserved_tokens": 20,
            "active_key_count": 1,
            "key_count": 2,
        }]
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_revoke_and_recreate_key_cannot_restore_account_allowance(tmp_path):
    conn = await connect(tmp_path / "frack.db")
    try:
        _, original = await create_key(conn, label="original", auth_user_id=7, daily_token_cap=100)
        await add_usage(conn, original.id, 100, 0)
        assert await revoke(conn, str(original.id))
        _, replacement = await create_key(conn, label="replacement", auth_user_id=7)
        assert await account_budget(conn, replacement.id, 0) == (100, 100, 0)
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_linking_a_key_keeps_the_larger_existing_cap(tmp_path):
    conn = await connect(tmp_path / "frack.db")
    try:
        _, key = await create_key(conn, label="dilu", daily_token_cap=100_000_000)
        linked = await assign_key_account(conn, key.id, 8)
        assert linked is not None
        assert linked.auth_user_id == 8
        assert (await account_budget(conn, key.id, 1_500_000))[0] == 100_000_000
        _, second = await create_key(conn, label="other", daily_token_cap=50)
        await assign_key_account(conn, second.id, 8)
        assert (await account_budget(conn, second.id, 1_500_000))[0] == 100_000_000
    finally:
        await conn.close()


async def test_account_quota_repairs_partially_migrated_empty_table(tmp_path):
    path = tmp_path / "frack.db"
    legacy = sqlite3.connect(path)
    legacy.executescript(
        "CREATE TABLE api_keys (id INTEGER PRIMARY KEY, key_hash TEXT UNIQUE NOT NULL, "
        "prefix TEXT NOT NULL, label TEXT NOT NULL, auth_user_id INTEGER, "
        "is_admin INTEGER NOT NULL DEFAULT 0, daily_token_cap INTEGER NOT NULL DEFAULT 0, "
        "models_json TEXT, revoked INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL); "
        "CREATE TABLE account_quotas (auth_user_id INTEGER PRIMARY KEY, daily_token_cap INTEGER NOT NULL DEFAULT 0, "
        "created_at REAL NOT NULL, updated_at REAL NOT NULL); "
        "INSERT INTO api_keys VALUES (1, 'a', 'a', 'one', 9, 0, 400, NULL, 0, 1);"
    )
    legacy.commit()
    legacy.close()
    conn = await connect(path)
    try:
        row = await (await conn.execute(
            "SELECT daily_token_cap FROM account_quotas WHERE auth_user_id=9"
        )).fetchone()
        assert row[0] == 400
    finally:
        await conn.close()
