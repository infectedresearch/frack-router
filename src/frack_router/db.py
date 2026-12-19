from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import aiosqlite

SCHEMA = """
CREATE TABLE IF NOT EXISTS api_keys (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key_hash TEXT NOT NULL UNIQUE,
    prefix TEXT NOT NULL,
    label TEXT NOT NULL,
    auth_user_id INTEGER,
    is_admin INTEGER NOT NULL DEFAULT 0,
    daily_token_cap INTEGER NOT NULL DEFAULT 0,
    models_json TEXT,
    revoked INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_keys_hash ON api_keys (key_hash);
CREATE INDEX IF NOT EXISTS idx_keys_prefix ON api_keys (prefix);
CREATE INDEX IF NOT EXISTS idx_keys_auth_user ON api_keys (auth_user_id);

CREATE TABLE IF NOT EXISTS account_quotas (
    auth_user_id INTEGER PRIMARY KEY,
    daily_token_cap INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS rollouts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rid TEXT NOT NULL UNIQUE,
    timestamp REAL NOT NULL,
    key_id INTEGER,
    key_label TEXT,
    model TEXT,
    backend TEXT,
    upstream_id TEXT,
    stream INTEGER NOT NULL DEFAULT 0,
    status INTEGER,
    error TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    cached_tokens INTEGER,
    wall_time_s REAL,
    request_json TEXT NOT NULL,
    response_json TEXT,
    output_text TEXT,
    thinking_text TEXT,
    usage_json TEXT,
    client_ip TEXT,
    user_agent TEXT,
    session_id TEXT,
    session_affinity TEXT,
    inbound_json TEXT,
    upstream_json TEXT,
    native_json TEXT,
    requested_model TEXT,
    route_reason TEXT,
    route_policy_version TEXT,
    route_candidates_json TEXT,
    route_attempts_json TEXT,
    decider_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_rollouts_ts ON rollouts (timestamp);
CREATE INDEX IF NOT EXISTS idx_rollouts_rid ON rollouts (rid);
CREATE INDEX IF NOT EXISTS idx_rollouts_key ON rollouts (key_id);

CREATE TABLE IF NOT EXISTS auto_policy_turns (
    rid TEXT PRIMARY KEY,
    timestamp REAL NOT NULL,
    session_id TEXT,
    model TEXT,
    prev_model TEXT,
    status INTEGER,
    route_reason TEXT,
    prompt_tokens INTEGER,
    cached_tokens INTEGER,
    streak INTEGER,
    cache_state TEXT,
    effort TEXT,
    stage TEXT,
    rule TEXT,
    shadow_model TEXT,
    shadow_effort TEXT
);
CREATE INDEX IF NOT EXISTS idx_auto_policy_turns_ts ON auto_policy_turns(timestamp);

CREATE TABLE IF NOT EXISTS decider_episodes (
    session_id TEXT NOT NULL,
    episode_index INTEGER NOT NULL,
    observed_at REAL NOT NULL,
    route_reason TEXT,
    route_tier TEXT,
    decider_json TEXT NOT NULL,
    PRIMARY KEY (session_id, episode_index)
);
CREATE INDEX IF NOT EXISTS idx_decider_episodes_observed ON decider_episodes(observed_at);

CREATE TABLE IF NOT EXISTS usage_daily (
    key_id INTEGER NOT NULL,
    day TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    requests INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (key_id, day)
);

CREATE TABLE IF NOT EXISTS global_usage_daily (
    day TEXT PRIMARY KEY,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    requests INTEGER NOT NULL DEFAULT 0
);

-- Unlike quota counters, these lifetime traffic totals are never reset.
-- Retained after rollouts move to the monthly archive database.
CREATE TABLE IF NOT EXISTS traffic_daily (
    day TEXT PRIMARY KEY,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    requests INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS quota_reservations (
    rid TEXT PRIMARY KEY,
    key_id INTEGER NOT NULL,
    day TEXT NOT NULL,
    tokens INTEGER NOT NULL CHECK(tokens >= 0),
    created_at REAL NOT NULL,
    owner_id TEXT NOT NULL,
    lease_expires_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_quota_reservations_key_day
    ON quota_reservations (key_id, day);
CREATE INDEX IF NOT EXISTS idx_quota_reservations_day
    ON quota_reservations (day);

CREATE TABLE IF NOT EXISTS router_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    episode_index INTEGER NOT NULL,
    key_id INTEGER,
    started_at REAL,
    ended_at REAL,
    requested_model TEXT,
    routed_model TEXT,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    requests INTEGER NOT NULL DEFAULT 0,
    label TEXT,
    confidence REAL NOT NULL DEFAULT 0,
    reason TEXT,
    UNIQUE (session_id, episode_index)
);
CREATE INDEX IF NOT EXISTS idx_episodes_session ON episodes (session_id);

CREATE TABLE IF NOT EXISTS episode_changes (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    episode_index INTEGER NOT NULL
);
CREATE TRIGGER IF NOT EXISTS episodes_preview_insert AFTER INSERT ON episodes BEGIN
    INSERT INTO episode_changes (session_id, episode_index)
    VALUES (NEW.session_id, NEW.episode_index);
END;
CREATE TRIGGER IF NOT EXISTS episodes_preview_update AFTER UPDATE ON episodes BEGIN
    INSERT INTO episode_changes (session_id, episode_index)
    VALUES (OLD.session_id, OLD.episode_index);
    INSERT INTO episode_changes (session_id, episode_index)
    SELECT NEW.session_id, NEW.episode_index
    WHERE NEW.session_id != OLD.session_id OR NEW.episode_index != OLD.episode_index;
END;
CREATE TRIGGER IF NOT EXISTS episodes_preview_delete AFTER DELETE ON episodes BEGIN
    INSERT INTO episode_changes (session_id, episode_index)
    VALUES (OLD.session_id, OLD.episode_index);
END;

CREATE TABLE IF NOT EXISTS persistence_outbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rid TEXT NOT NULL UNIQUE,
    archive_required INTEGER NOT NULL DEFAULT 1,
    archive_offset INTEGER,
    access_offset INTEGER,
    archive_done INTEGER NOT NULL DEFAULT 0,
    access_done INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_persistence_outbox_pending
    ON persistence_outbox (archive_done, access_done, id);

-- Subscription-plan headroom. Rows are append-only observations so we can both
-- show "what is left" and regress plan burn against tokens spent.
CREATE TABLE IF NOT EXISTS quota_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    observed_at REAL NOT NULL,
    provider TEXT NOT NULL,
    window TEXT NOT NULL,
    utilization REAL,
    resets_at REAL,
    source TEXT NOT NULL,
    rid TEXT,
    detail_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_quota_snapshots_lookup
    ON quota_snapshots (provider, window, observed_at DESC);
CREATE INDEX IF NOT EXISTS idx_quota_snapshots_rid ON quota_snapshots (rid);

CREATE TABLE IF NOT EXISTS provider_spend (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    observed_at REAL NOT NULL,
    provider TEXT NOT NULL,
    usd REAL NOT NULL,
    rid TEXT
);
CREATE INDEX IF NOT EXISTS idx_provider_spend_provider
    ON provider_spend (provider, id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_provider_spend_rid
    ON provider_spend (provider, rid) WHERE rid IS NOT NULL;
"""


async def connect(path: Path) -> aiosqlite.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = await aiosqlite.connect(path)
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA journal_mode=WAL")
    await conn.execute("PRAGMA foreign_keys=ON")
    # Quota writes were dropped after 5s while a 2GB WAL was locked. 30s lets a
    # checkpoint or a blob write finish instead of silently losing plan headroom.
    await conn.execute("PRAGMA busy_timeout=30000")
    cur = await conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'global_usage_daily'"
    )
    had_global_usage = await cur.fetchone() is not None
    cur = await conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'traffic_daily'"
    )
    had_traffic = await cur.fetchone() is not None
    await conn.executescript(SCHEMA)
    now = time.time()
    await conn.execute(
        "INSERT INTO account_quotas (auth_user_id, daily_token_cap, created_at, updated_at) "
        "SELECT auth_user_id, MAX(CASE WHEN daily_token_cap>0 THEN daily_token_cap ELSE 0 END), ?, ? "
        "FROM api_keys WHERE auth_user_id IS NOT NULL AND revoked=0 "
        "GROUP BY auth_user_id "
        "ON CONFLICT(auth_user_id) DO NOTHING",
        (now, now),
    )
    cur = await conn.execute("PRAGMA table_info(quota_reservations)")
    reservation_cols = {row[1] for row in await cur.fetchall()}
    for column, declaration in (
        ("owner_id", "TEXT"),
        ("lease_expires_at", "REAL"),
    ):
        if column not in reservation_cols:
            try:
                await conn.execute(
                    f"ALTER TABLE quota_reservations ADD COLUMN {column} {declaration}"
                )
            except sqlite3.OperationalError as exc:
                if "duplicate column" not in str(exc).lower():
                    raise
    await conn.execute(
        "UPDATE quota_reservations SET owner_id=COALESCE(owner_id,'legacy'), "
        "lease_expires_at=COALESCE(lease_expires_at,0)"
    )
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_quota_reservations_expiry "
        "ON quota_reservations (lease_expires_at)"
    )
    if not had_global_usage:
        await conn.execute(
            "INSERT INTO global_usage_daily (day, prompt_tokens, completion_tokens, requests) "
            "SELECT day, SUM(prompt_tokens), SUM(completion_tokens), SUM(requests) "
            "FROM usage_daily GROUP BY day"
        )
    if not had_traffic:
        # One-time bootstrap from the existing cumulative daily usage, before
        # archive pruning can hide old rollouts from the hot database. Future
        # manual quota resets affect only usage_daily/global_usage_daily.
        await conn.execute(
            "INSERT OR IGNORE INTO traffic_daily (day, prompt_tokens, completion_tokens, requests) "
            "SELECT day, prompt_tokens, completion_tokens, requests FROM global_usage_daily"
        )
    cur = await conn.execute("PRAGMA table_info(rollouts)")
    cols = {row[1] for row in await cur.fetchall()}
    for col in (
        "client_ip",
        "user_agent",
        "thinking_text",
        "session_id",
        "session_affinity",
        "inbound_json",
        "upstream_json",
        "native_json",
        "requested_model",
        "route_reason",
        "route_policy_version",
        "route_candidates_json",
        "route_attempts_json",
        "route_tier",
        "route_degraded",
        "decider_json",
        "route_effort",
        "route_cache_state",
        "route_streak_position",
        "route_shadow_json",
    ):
        if col not in cols:
            await conn.execute(f"ALTER TABLE rollouts ADD COLUMN {col} TEXT")
    await conn.execute("CREATE INDEX IF NOT EXISTS idx_rollouts_session ON rollouts (session_id)")
    # Covering indexes so admin counts do not read the request body.
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_rollouts_auto_reason "
        "ON rollouts(requested_model, route_reason)"
    )
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_rollouts_auto_policy "
        "ON rollouts(requested_model, route_policy_version)"
    )
    # Covers the efficiency report so it does not read the request body.
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_rollouts_efficiency ON rollouts("
        "timestamp, requested_model, model, status, prompt_tokens, "
        "completion_tokens, cached_tokens, route_reason, route_tier)"
    )
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_rollouts_auto_failover ON rollouts(requested_model) "
        "WHERE requested_model = 'auto' AND instr(route_attempts_json, '},{') > 0"
    )
    await conn.commit()
    return conn


def wal_file(path: Path) -> Path:
    return Path(str(path) + "-wal")


def wal_status(path: Path) -> dict[str, int | float]:
    """Size of the WAL on disk. A multi-GB file means checkpointing is stuck."""
    wal = wal_file(path)
    try:
        size = wal.stat().st_size if wal.exists() else 0
    except OSError:
        size = 0
    return {"wal_bytes": size, "wal_mb": round(size / 1_000_000, 1)}
