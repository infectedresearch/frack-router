from __future__ import annotations

import hashlib
import json
import secrets
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import aiosqlite


def hash_key(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


def new_key() -> str:
    return "frk_" + secrets.token_urlsafe(32)


@dataclass
class ApiKey:
    id: int
    key_hash: str
    prefix: str
    label: str
    auth_user_id: int | None
    is_admin: bool
    daily_token_cap: int
    models: tuple[str, ...] | None
    revoked: bool
    created_at: float

    @classmethod
    def from_row(cls, row: aiosqlite.Row) -> ApiKey:
        models = None
        raw = row["models_json"]
        if raw:
            parsed = json.loads(raw)
            models = tuple(parsed)
        return cls(
            id=row["id"],
            key_hash=row["key_hash"],
            prefix=row["prefix"],
            label=row["label"],
            auth_user_id=row["auth_user_id"],
            is_admin=bool(row["is_admin"]),
            daily_token_cap=int(row["daily_token_cap"] or 0),
            models=models,
            revoked=bool(row["revoked"]),
            created_at=float(row["created_at"]),
        )

    def public_dict(self) -> dict:
        return {
            "id": self.id,
            "prefix": self.prefix,
            "label": self.label,
            "auth_user_id": self.auth_user_id,
            "is_admin": self.is_admin,
            "daily_token_cap": self.daily_token_cap,
            "models": list(self.models) if self.models is not None else None,
            "revoked": self.revoked,
            "created_at": self.created_at,
        }


async def create_key(
    conn: aiosqlite.Connection,
    *,
    label: str,
    auth_user_id: int | None = None,
    is_admin: bool = False,
    daily_token_cap: int = 0,
    models: list[str] | None = None,
) -> tuple[str, ApiKey]:
    raw = new_key()
    digest = hash_key(raw)
    prefix = raw[:12]
    now = time.time()
    cur = await conn.execute(
        "INSERT INTO api_keys (key_hash, prefix, label, auth_user_id, is_admin, "
        "daily_token_cap, models_json, revoked, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
        (
            digest,
            prefix,
            label,
            auth_user_id,
            1 if is_admin else 0,
            daily_token_cap,
            json.dumps(models) if models is not None else None,
            0,
            now,
        ),
    )
    key_id = int(cur.lastrowid)
    if auth_user_id is not None:
        await conn.execute(
            "INSERT INTO account_quotas (auth_user_id, daily_token_cap, created_at, updated_at) "
            "VALUES (?, ?, ?, ?) ON CONFLICT(auth_user_id) DO NOTHING",
            (auth_user_id, max(0, int(daily_token_cap)), now, now),
        )
    await conn.commit()
    key = ApiKey(
        id=key_id,
        key_hash=digest,
        prefix=prefix,
        label=label,
        auth_user_id=auth_user_id,
        is_admin=is_admin,
        daily_token_cap=daily_token_cap,
        models=tuple(models) if models is not None else None,
        revoked=False,
        created_at=now,
    )
    return raw, key


async def get_by_raw(conn: aiosqlite.Connection, raw: str) -> ApiKey | None:
    if not raw.startswith("frk_"):
        return None
    cur = await conn.execute(
        "SELECT * FROM api_keys WHERE key_hash = ?", (hash_key(raw),)
    )
    row = await cur.fetchone()
    if not row:
        return None
    key = ApiKey.from_row(row)
    if key.revoked:
        return None
    return key


async def get_by_id(conn: aiosqlite.Connection, key_id: int) -> ApiKey | None:
    cur = await conn.execute("SELECT * FROM api_keys WHERE id = ?", (key_id,))
    row = await cur.fetchone()
    return ApiKey.from_row(row) if row else None


async def resolve_key(conn: aiosqlite.Connection, prefix_or_id: str) -> ApiKey | None:
    if prefix_or_id.isdigit():
        return await get_by_id(conn, int(prefix_or_id))
    cur = await conn.execute(
        "SELECT * FROM api_keys WHERE prefix = ? OR key_hash = ?",
        (prefix_or_id, prefix_or_id),
    )
    row = await cur.fetchone()
    return ApiKey.from_row(row) if row else None


async def rotate_key(conn: aiosqlite.Connection, key_id: int) -> tuple[str, ApiKey] | None:
    key = await get_by_id(conn, key_id)
    if key is None or key.revoked:
        return None
    raw = new_key()
    digest = hash_key(raw)
    prefix = raw[:12]
    await conn.execute(
        "UPDATE api_keys SET key_hash = ?, prefix = ? WHERE id = ?",
        (digest, prefix, key_id),
    )
    await conn.commit()
    updated = await get_by_id(conn, key_id)
    if updated is None:
        return None
    return raw, updated


async def assign_key_account(
    conn: aiosqlite.Connection, key_id: int, auth_user_id: int
) -> ApiKey | None:
    key = await get_by_id(conn, key_id)
    if key is None or key.revoked:
        return None
    auth_user_id = int(auth_user_id)
    now = time.time()
    cur = await conn.execute(
        "SELECT daily_token_cap FROM account_quotas WHERE auth_user_id=?",
        (auth_user_id,),
    )
    existing = await cur.fetchone()
    preserved = max(int(key.daily_token_cap or 0), int(existing[0] or 0) if existing else 0)
    await conn.execute(
        "INSERT INTO account_quotas (auth_user_id, daily_token_cap, created_at, updated_at) "
        "VALUES (?, ?, ?, ?) ON CONFLICT(auth_user_id) DO UPDATE SET "
        "daily_token_cap=MAX(account_quotas.daily_token_cap, excluded.daily_token_cap), "
        "updated_at=excluded.updated_at",
        (auth_user_id, preserved, now, now),
    )
    await conn.execute(
        "UPDATE api_keys SET auth_user_id=? WHERE id=?",
        (auth_user_id, key_id),
    )
    await conn.commit()
    return await get_by_id(conn, key_id)


async def set_account_daily_token_cap(
    conn: aiosqlite.Connection, auth_user_id: int, cap: int
) -> int:
    cap = max(0, int(cap))
    now = time.time()
    await conn.execute(
        "INSERT INTO account_quotas (auth_user_id, daily_token_cap, created_at, updated_at) "
        "VALUES (?, ?, ?, ?) ON CONFLICT(auth_user_id) DO UPDATE SET "
        "daily_token_cap=excluded.daily_token_cap, updated_at=excluded.updated_at",
        (auth_user_id, cap, now, now),
    )
    await conn.commit()
    return cap


async def set_daily_token_cap(conn: aiosqlite.Connection, key_id: int, cap: int) -> ApiKey | None:
    key = await get_by_id(conn, key_id)
    if key is None:
        return None
    if key.auth_user_id is not None:
        await set_account_daily_token_cap(conn, key.auth_user_id, cap)
        return await get_by_id(conn, key_id)
    cap = max(0, int(cap))
    await conn.execute("UPDATE api_keys SET daily_token_cap = ? WHERE id = ?", (cap, key_id))
    await conn.commit()
    return await get_by_id(conn, key_id)


async def reset_account_daily_usage(conn: aiosqlite.Connection, auth_user_id: int) -> bool:
    cur = await conn.execute(
        "SELECT 1 FROM api_keys WHERE auth_user_id=? LIMIT 1", (auth_user_id,)
    )
    if not await cur.fetchone():
        return False
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    await conn.execute(
        "DELETE FROM usage_daily WHERE day=? AND key_id IN "
        "(SELECT id FROM api_keys WHERE auth_user_id=?)",
        (day, auth_user_id),
    )
    await conn.commit()
    return True


async def reset_daily_usage(conn: aiosqlite.Connection, key_id: int) -> bool:
    key = await get_by_id(conn, key_id)
    if key is None:
        return False
    if key.auth_user_id is not None:
        return await reset_account_daily_usage(conn, key.auth_user_id)
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    await conn.execute("DELETE FROM usage_daily WHERE key_id = ? AND day = ?", (key_id, day))
    await conn.commit()
    return True


async def list_keys(conn: aiosqlite.Connection) -> list[ApiKey]:
    cur = await conn.execute("SELECT * FROM api_keys ORDER BY id DESC")
    rows = await cur.fetchall()
    return [ApiKey.from_row(r) for r in rows]


async def revoke(conn: aiosqlite.Connection, prefix_or_id: str) -> bool:
    if prefix_or_id.isdigit():
        cur = await conn.execute(
            "UPDATE api_keys SET revoked = 1 WHERE id = ?", (int(prefix_or_id),)
        )
    else:
        cur = await conn.execute(
            "UPDATE api_keys SET revoked = 1 WHERE prefix = ? OR key_hash = ?",
            (prefix_or_id, prefix_or_id),
        )
    await conn.commit()
    return cur.rowcount > 0


async def account_budget(
    conn: aiosqlite.Connection, key_id: int, default_cap: int, *, now: float | None = None
) -> tuple[int, int, int]:
    """Cap, used, and reserved for this key.

    Keys that share an auth_user_id draw one allowance. An explicit cap wins;
    a 0 cap means the default, applied once to the account rather than once
    per machine.
    """
    cur = await conn.execute(
        "SELECT auth_user_id, daily_token_cap, revoked FROM api_keys WHERE id=?",
        (key_id,),
    )
    row = await cur.fetchone()
    if not row or row["revoked"]:
        return 0, 0, 0
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    now = time.time() if now is None else now
    auth_user_id = row["auth_user_id"]
    if auth_user_id is None:
        ids = [key_id]
        cap = int(row["daily_token_cap"] or 0) or int(default_cap or 0)
    else:
        cur = await conn.execute(
            "SELECT id FROM api_keys WHERE auth_user_id=?", (auth_user_id,)
        )
        rows = await cur.fetchall()
        ids = [int(item["id"]) for item in rows]
        cur = await conn.execute(
            "SELECT daily_token_cap FROM account_quotas WHERE auth_user_id=?", (auth_user_id,)
        )
        quota = await cur.fetchone()
        if quota is None:
            # Compatibility for databases opened before the additive migration.
            cur = await conn.execute(
                "SELECT MAX(daily_token_cap) FROM api_keys "
                "WHERE auth_user_id=? AND daily_token_cap>0",
                (auth_user_id,),
            )
            legacy = await cur.fetchone()
            cap = int(legacy[0] or 0) if legacy else 0
        else:
            cap = int(quota["daily_token_cap"] or 0)
        cap = cap or int(default_cap or 0)
    marks = ",".join("?" for _ in ids)
    cur = await conn.execute(
        f"SELECT COALESCE(SUM(prompt_tokens + completion_tokens), 0) FROM usage_daily "
        f"WHERE day=? AND key_id IN ({marks})",
        (day, *ids),
    )
    used = int((await cur.fetchone())[0] or 0)
    cur = await conn.execute(
        f"SELECT COALESCE(SUM(tokens), 0) FROM quota_reservations "
        f"WHERE day=? AND COALESCE(lease_expires_at,0)>? AND key_id IN ({marks})",
        (day, now, *ids),
    )
    reserved = int((await cur.fetchone())[0] or 0)
    return cap, used, reserved


async def list_account_quotas(
    conn: aiosqlite.Connection, default_cap: int, *, now: float | None = None
) -> list[dict]:
    cur = await conn.execute(
        "SELECT auth_user_id FROM account_quotas UNION "
        "SELECT DISTINCT auth_user_id FROM api_keys WHERE auth_user_id IS NOT NULL "
        "ORDER BY auth_user_id"
    )
    accounts = []
    for row in await cur.fetchall():
        auth_user_id = int(row["auth_user_id"])
        cur = await conn.execute(
            "SELECT id, revoked FROM api_keys WHERE auth_user_id=?", (auth_user_id,)
        )
        keys = await cur.fetchall()
        key_ids = [int(key["id"]) for key in keys]
        active_ids = [int(key["id"]) for key in keys if not key["revoked"]]
        cur = await conn.execute(
            "SELECT daily_token_cap FROM account_quotas WHERE auth_user_id=?", (auth_user_id,)
        )
        quota = await cur.fetchone()
        cap = int(quota["daily_token_cap"] or 0) if quota else 0
        cap = cap or int(default_cap or 0)
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        used = reserved = 0
        if key_ids:
            marks = ",".join("?" for _ in key_ids)
            cur = await conn.execute(
                f"SELECT COALESCE(SUM(prompt_tokens + completion_tokens), 0) FROM usage_daily "
                f"WHERE day=? AND key_id IN ({marks})",
                (day, *key_ids),
            )
            used = int((await cur.fetchone())[0] or 0)
            current = time.time() if now is None else now
            cur = await conn.execute(
                f"SELECT COALESCE(SUM(tokens), 0) FROM quota_reservations "
                f"WHERE day=? AND COALESCE(lease_expires_at,0)>? AND key_id IN ({marks})",
                (day, current, *key_ids),
            )
            reserved = int((await cur.fetchone())[0] or 0)
        accounts.append({
            "auth_user_id": auth_user_id,
            "daily_token_cap": cap,
            "tokens_today": used,
            "reserved_tokens": reserved,
            "active_key_count": len(active_ids),
            "key_count": len(key_ids),
        })
    return accounts


async def daily_usage(conn: aiosqlite.Connection, key_id: int) -> int:
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    cur = await conn.execute(
        "SELECT prompt_tokens + completion_tokens FROM usage_daily WHERE key_id = ? AND day = ?",
        (key_id, day),
    )
    row = await cur.fetchone()
    if not row:
        return 0
    return int(row[0] or 0)


async def daily_reserved(conn: aiosqlite.Connection, key_id: int) -> int:
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    cur = await conn.execute(
        "SELECT COALESCE(SUM(tokens), 0) FROM quota_reservations "
        "WHERE key_id = ? AND day = ? AND COALESCE(lease_expires_at,0) > ?",
        (key_id, day, time.time()),
    )
    row = await cur.fetchone()
    return int(row[0] or 0) if row else 0


async def global_daily_usage(conn: aiosqlite.Connection) -> int:
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    cur = await conn.execute(
        "SELECT prompt_tokens + completion_tokens FROM global_usage_daily WHERE day = ?",
        (day,),
    )
    row = await cur.fetchone()
    return int(row[0] or 0) if row else 0


async def global_daily_reserved(conn: aiosqlite.Connection) -> int:
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    cur = await conn.execute(
        "SELECT COALESCE(SUM(tokens), 0) FROM quota_reservations "
        "WHERE day = ? AND COALESCE(lease_expires_at,0) > ?",
        (day, time.time()),
    )
    row = await cur.fetchone()
    return int(row[0] or 0) if row else 0


async def reset_global_daily_usage(conn: aiosqlite.Connection) -> None:
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    await conn.execute("DELETE FROM global_usage_daily WHERE day = ?", (day,))
    await conn.commit()


async def get_global_daily_token_cap(conn: aiosqlite.Connection, default: int) -> int:
    cur = await conn.execute(
        "SELECT value FROM router_settings WHERE key = 'global_daily_token_cap'"
    )
    row = await cur.fetchone()
    if not row:
        return max(0, int(default))
    try:
        return max(0, int(row[0]))
    except (TypeError, ValueError):
        return max(0, int(default))


async def set_global_daily_token_cap(conn: aiosqlite.Connection, cap: int) -> int:
    cap = max(0, int(cap))
    await conn.execute(
        "INSERT INTO router_settings (key, value) VALUES ('global_daily_token_cap', ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (str(cap),),
    )
    await conn.commit()
    return cap


async def add_usage(
    conn: aiosqlite.Connection,
    key_id: int,
    prompt_tokens: int,
    completion_tokens: int,
) -> None:
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    await add_usage_tx(conn, key_id, day, prompt_tokens, completion_tokens)
    await conn.commit()


async def add_usage_tx(
    conn: aiosqlite.Connection,
    key_id: int,
    day: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> None:
    await conn.execute(
        "INSERT INTO usage_daily (key_id, day, prompt_tokens, completion_tokens, requests) "
        "VALUES (?, ?, ?, ?, 1) "
        "ON CONFLICT(key_id, day) DO UPDATE SET "
        "prompt_tokens = prompt_tokens + excluded.prompt_tokens, "
        "completion_tokens = completion_tokens + excluded.completion_tokens, "
        "requests = requests + 1",
        (key_id, day, prompt_tokens, completion_tokens),
    )
    await conn.execute(
        "INSERT INTO global_usage_daily (day, prompt_tokens, completion_tokens, requests) "
        "VALUES (?, ?, ?, 1) "
        "ON CONFLICT(day) DO UPDATE SET "
        "prompt_tokens = prompt_tokens + excluded.prompt_tokens, "
        "completion_tokens = completion_tokens + excluded.completion_tokens, "
        "requests = requests + 1",
        (day, prompt_tokens, completion_tokens),
    )
    await conn.execute(
        "INSERT INTO traffic_daily (day, prompt_tokens, completion_tokens, requests) "
        "VALUES (?, ?, ?, 1) "
        "ON CONFLICT(day) DO UPDATE SET "
        "prompt_tokens = prompt_tokens + excluded.prompt_tokens, "
        "completion_tokens = completion_tokens + excluded.completion_tokens, "
        "requests = requests + 1",
        (day, prompt_tokens, completion_tokens),
    )
