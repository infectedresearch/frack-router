from __future__ import annotations

import json
import time
import zlib
from collections import Counter
from typing import Any

import aiosqlite

from .auto_route import (
    AUTO_POLICY_VERSION,
    choose_model,
    current_episode_messages,
    is_correction,
    label_from_messages,
    opening_user_text,
    user_episode_index,
)
from .capture_codec import decode_json

_PREVIEW_STATE_KEY = "auto_policy_preview_state_v1"
_PREVIEW_STATE_VERSION = 1


def _messages(raw: str | bytes | None) -> list[Any]:
    try:
        request = decode_json(raw) if raw else {}
    except (TypeError, ValueError, zlib.error):
        return []
    from .request_view import request_messages
    messages = request_messages(request) if isinstance(request, dict) else None
    return messages if isinstance(messages, list) else []


def assemble_episode_rows(rollouts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    episodes: dict[tuple[str, int], dict[str, Any]] = {}
    seen_indices: dict[str, set[int]] = {}

    for rollout in sorted(rollouts, key=lambda row: (float(row.get("timestamp") or 0), int(row.get("id") or 0))):
        session_id = str(rollout.get("session_id") or "")
        if not session_id:
            continue
        messages = _messages(rollout["request_json"])
        index = user_episode_index(messages)
        key = (session_id, index)
        ts = float(rollout.get("timestamp") or 0)
        episode = episodes.get(key)
        if episode is None:
            episode = {
                "session_id": session_id,
                "episode_index": index,
                "key_id": rollout.get("key_id"),
                "started_at": ts,
                "ended_at": ts,
                "requested_model": rollout.get("requested_model") or rollout.get("model") or "",
                "routed_model": rollout.get("model") or "",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "requests": 0,
                "label": "unlabeled",
                "confidence": 0.0,
                "reason": "",
            }
            episodes[key] = episode
        episode["ended_at"] = ts
        episode["requested_model"] = rollout.get("requested_model") or rollout.get("model") or ""
        episode["routed_model"] = rollout.get("model") or ""
        episode["prompt_tokens"] += int(rollout.get("prompt_tokens") or 0)
        episode["completion_tokens"] += int(rollout.get("completion_tokens") or 0)
        episode["requests"] += 1

        label, confidence, reason = label_from_messages(
            current_episode_messages(messages), rollout.get("status")
        )
        if label != "unlabeled":
            episode["label"] = label
            episode["confidence"] = confidence
            episode["reason"] = reason
        elif episode["label"] == "infra" and (rollout.get("status") or 0) < 400:
            episode["label"] = "unlabeled"
            episode["confidence"] = 0.0
            episode["reason"] = ""

        seen = seen_indices.setdefault(session_id, set())
        if index not in seen:
            seen.add(index)
            if index > 1 and is_correction(opening_user_text(messages)):
                previous = episodes.get((session_id, index - 1))
                if previous:
                    previous["label"] = "correction"
                    previous["confidence"] = 0.8
                    previous["reason"] = "next user turn is an explicit correction"

    return sorted(episodes.values(), key=lambda row: (row["session_id"], row["episode_index"]))


async def rebuild_episodes(
    conn: aiosqlite.Connection,
    *,
    session_id: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    sql = (
        "SELECT id, timestamp, key_id, model, requested_model, status, "
        "prompt_tokens, completion_tokens, session_id, request_json "
        "FROM rollouts WHERE session_id IS NOT NULL AND session_id != ''"
    )
    params: tuple[Any, ...] = ()
    if session_id:
        sql += " AND session_id = ?"
        params = (session_id,)
    sql += " ORDER BY timestamp, id"
    cursor = await conn.execute(sql, params)
    rollouts = [dict(row) for row in await cursor.fetchall()]
    episodes = assemble_episode_rows(rollouts)
    if not dry_run:
        if session_id:
            await conn.execute("DELETE FROM episodes WHERE session_id = ?", (session_id,))
        else:
            await conn.execute("DELETE FROM episodes")
        await conn.executemany(
            "INSERT INTO episodes (session_id, episode_index, key_id, started_at, ended_at, "
            "requested_model, routed_model, prompt_tokens, completion_tokens, requests, "
            "label, confidence, reason) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    row["session_id"], row["episode_index"], row["key_id"],
                    row["started_at"], row["ended_at"], row["requested_model"],
                    row["routed_model"], row["prompt_tokens"], row["completion_tokens"],
                    row["requests"], row["label"], row["confidence"], row["reason"],
                )
                for row in episodes
            ],
        )
        await conn.commit()
    return {
        "dry_run": dry_run,
        "rollouts": len(rollouts),
        "sessions": len({row["session_id"] for row in episodes}),
        "episodes": len(episodes),
        "labels": dict(sorted(Counter(row["label"] for row in episodes).items())),
    }


async def list_episodes(conn: aiosqlite.Connection, *, limit: int = 20) -> list[dict[str, Any]]:
    cursor = await conn.execute(
        "SELECT * FROM episodes ORDER BY ended_at DESC, id DESC LIMIT ?", (limit,)
    )
    return [dict(row) for row in await cursor.fetchall()]


async def evaluate_routing(
    conn: aiosqlite.Connection,
    *,
    available: set[str],
    session_id: str | None = None,
) -> dict[str, Any]:
    outcome_sql = "SELECT session_id, episode_index, label FROM episodes"
    rollout_sql = (
        "SELECT id, timestamp, session_id, request_json FROM rollouts "
        "WHERE session_id IS NOT NULL AND session_id != ''"
    )
    params: tuple[Any, ...] = ()
    if session_id:
        outcome_sql += " WHERE session_id = ?"
        rollout_sql += " AND session_id = ?"
        params = (session_id,)
    outcome_cursor = await conn.execute(outcome_sql, params)
    outcomes = {
        (str(row["session_id"]), int(row["episode_index"])): str(row["label"] or "unlabeled")
        for row in await outcome_cursor.fetchall()
    }
    rollout_sql += " ORDER BY timestamp, id"
    cursor = await conn.execute(rollout_sql, params)
    first_routes: dict[tuple[str, int], str] = {}
    sticky: dict[tuple[str, int], str] = {}
    async for rollout in cursor:
        messages = _messages(rollout["request_json"])
        key = (str(rollout["session_id"]), user_episode_index(messages))
        route = choose_model(messages, available=available, sticky=sticky.get(key))
        sticky[key] = route
        first_routes.setdefault(key, route)

    routes: dict[str, Counter[str]] = {}
    for key, model in first_routes.items():
        routes.setdefault(model, Counter())[outcomes.get(key, "unlabeled")] += 1
    route_rows = []
    for model, labels in sorted(routes.items(), key=lambda item: (-sum(item[1].values()), item[0])):
        total = sum(labels.values())
        route_rows.append(
            {
                "model": model,
                "episodes": total,
                "share_pct": round(total * 100 / len(first_routes), 1) if first_routes else 0,
                "labels": dict(sorted(labels.items())),
            }
        )
    return {
        "mode": "local_policy_preview",
        "inference_requests": 0,
        "episodes": len(first_routes),
        "labels": dict(sorted(Counter(outcomes.values()).items())),
        "routes": route_rows,
    }


async def auto_episode_summary(
    conn: aiosqlite.Connection,
) -> dict[str, Any]:
    cursor = await conn.execute(
        "SELECT routed_model, label, COUNT(*) AS episodes "
        "FROM episodes WHERE requested_model = 'auto' "
        "GROUP BY routed_model, label ORDER BY routed_model, label"
    )
    live_rows = await cursor.fetchall()
    live_labels: Counter[str] = Counter()
    live_routes: dict[str, Counter[str]] = {}
    for row in live_rows:
        count = int(row["episodes"] or 0)
        model = str(row["routed_model"] or "unknown")
        label = str(row["label"] or "unlabeled")
        live_labels[label] += count
        live_routes.setdefault(model, Counter())[label] += count
    live_total = sum(live_labels.values())
    cursor = await conn.execute(
        "SELECT COALESCE(route_reason, 'unknown') AS reason, COUNT(*) AS requests "
        "FROM rollouts WHERE requested_model = 'auto' GROUP BY route_reason ORDER BY requests DESC"
    )
    live_reasons = {str(row["reason"]): int(row["requests"]) for row in await cursor.fetchall()}
    cursor = await conn.execute(
        "SELECT COALESCE(route_policy_version, 'unknown') AS version, COUNT(*) AS requests "
        "FROM rollouts WHERE requested_model = 'auto' "
        "GROUP BY route_policy_version ORDER BY requests DESC"
    )
    policy_versions = {
        str(row["version"]): int(row["requests"]) for row in await cursor.fetchall()
    }
    cursor = await conn.execute(
        "SELECT COUNT(*) FROM rollouts WHERE requested_model = 'auto' "
        "AND instr(route_attempts_json, '},{') > 0"
    )
    failovers = int((await cursor.fetchone())[0] or 0)
    cursor = await conn.execute(
        "SELECT value FROM router_settings WHERE key = 'auto_policy_preview'"
    )
    cached = await cursor.fetchone()
    preview = None
    if cached:
        try:
            preview = json.loads(cached[0])
        except (TypeError, ValueError):
            preview = None
    return {
        "live": {
            "episodes": live_total,
            "labels": dict(sorted(live_labels.items())),
            "routes": [
                {
                    "model": model,
                    "episodes": sum(labels.values()),
                    "share_pct": round(sum(labels.values()) * 100 / live_total, 1) if live_total else 0,
                    "labels": dict(sorted(labels.items())),
                }
                for model, labels in sorted(
                    live_routes.items(), key=lambda item: (-sum(item[1].values()), item[0])
                )
            ],
            "reasons": live_reasons,
            "policy_versions": policy_versions,
            "failovers": failovers,
        },
        "preview": preview,
    }


def _state_entry(state: dict[str, Any], session_id: str, index: int) -> dict[str, Any]:
    sessions = state.setdefault("sessions", {})
    episodes = sessions.setdefault(session_id, {})
    return episodes.setdefault(
        str(index),
        {
            "first_route": None,
            "sticky_route": None,
            "last_timestamp": 0.0,
            "last_rollout_id": 0,
            "outcome_label": None,
        },
    )


def _render_preview(state: dict[str, Any], refresh_mode: str, processed: int) -> dict[str, Any]:
    labels: Counter[str] = Counter()
    routes: dict[str, Counter[str]] = {}
    for episodes in state.get("sessions", {}).values():
        for episode in episodes.values():
            outcome = episode.get("outcome_label")
            if outcome is not None:
                labels[str(outcome)] += 1
            route = episode.get("first_route")
            if route:
                routes.setdefault(str(route), Counter())[str(outcome or "unlabeled")] += 1
    total = sum(sum(counts.values()) for counts in routes.values())
    return {
        "mode": "local_policy_preview",
        "refresh_mode": refresh_mode,
        "policy_version": state["policy_version"],
        "available_models": state["available_models"],
        "rollout_cursor": state["rollout_cursor"],
        "processed_rollouts": processed,
        "inference_requests": 0,
        "episodes": total,
        "labels": dict(sorted(labels.items())),
        "routes": [
            {
                "model": model,
                "episodes": sum(counts.values()),
                "share_pct": round(sum(counts.values()) * 100 / total, 1) if total else 0,
                "labels": dict(sorted(counts.items())),
            }
            for model, counts in sorted(
                routes.items(), key=lambda item: (-sum(item[1].values()), item[0])
            )
        ],
        "generated_at": time.time(),
    }


async def _full_preview_state(
    conn: aiosqlite.Connection,
    available: set[str],
    rollout_cursor: int,
    change_cursor: int,
) -> tuple[dict[str, Any], int]:
    state: dict[str, Any] = {
        "schema_version": _PREVIEW_STATE_VERSION,
        "policy_version": AUTO_POLICY_VERSION,
        "available_models": sorted(available),
        "rollout_cursor": rollout_cursor,
        "episode_change_cursor": change_cursor,
        "sessions": {},
    }
    cursor = await conn.execute("SELECT session_id,episode_index,label FROM episodes")
    for row in await cursor.fetchall():
        entry = _state_entry(state, str(row["session_id"]), int(row["episode_index"]))
        entry["outcome_label"] = str(row["label"] or "unlabeled")
    cursor = await conn.execute(
        "SELECT id,timestamp,session_id,request_json FROM rollouts "
        "WHERE session_id IS NOT NULL AND session_id != '' ORDER BY timestamp,id"
    )
    processed = 0
    async for row in cursor:
        messages = _messages(row["request_json"])
        entry = _state_entry(
            state, str(row["session_id"]), user_episode_index(messages)
        )
        route = choose_model(
            messages, available=available, sticky=entry.get("sticky_route")
        )
        entry["first_route"] = entry.get("first_route") or route
        entry["sticky_route"] = route
        entry["last_timestamp"] = float(row["timestamp"] or 0)
        entry["last_rollout_id"] = int(row["id"])
        processed += 1
    return state, processed


async def refresh_auto_policy_preview(
    conn: aiosqlite.Connection,
    *,
    available: set[str],
) -> dict[str, Any]:
    await conn.execute("BEGIN")
    try:
        cursor = await conn.execute("SELECT COALESCE(MAX(id),0) FROM rollouts")
        rollout_bound = int((await cursor.fetchone())[0])
        cursor = await conn.execute("SELECT COALESCE(MAX(seq),0) FROM episode_changes")
        change_bound = int((await cursor.fetchone())[0])
        cursor = await conn.execute(
            "SELECT value FROM router_settings WHERE key=?", (_PREVIEW_STATE_KEY,)
        )
        row = await cursor.fetchone()
        state = None
        if row:
            try:
                candidate = json.loads(row[0])
                if (
                    candidate.get("schema_version") == _PREVIEW_STATE_VERSION
                    and candidate.get("policy_version") == AUTO_POLICY_VERSION
                    and candidate.get("available_models") == sorted(available)
                    and isinstance(candidate.get("sessions"), dict)
                ):
                    state = candidate
            except (AttributeError, TypeError, ValueError):
                pass

        refresh_mode = "incremental"
        processed = 0
        if state is None:
            refresh_mode = "full"
            state, processed = await _full_preview_state(
                conn, available, rollout_bound, change_bound
            )
        else:
            cursor = await conn.execute(
                "SELECT id,timestamp,session_id,request_json FROM rollouts "
                "WHERE id>? AND id<=? ORDER BY timestamp,id",
                (int(state.get("rollout_cursor") or 0), rollout_bound),
            )
            unsafe = False
            async for new_rollout in cursor:
                if not new_rollout["session_id"]:
                    continue
                messages = _messages(new_rollout["request_json"])
                entry = _state_entry(
                    state,
                    str(new_rollout["session_id"]),
                    user_episode_index(messages),
                )
                order = (float(new_rollout["timestamp"] or 0), int(new_rollout["id"]))
                previous = (
                    float(entry.get("last_timestamp") or 0),
                    int(entry.get("last_rollout_id") or 0),
                )
                if entry.get("last_rollout_id") and order < previous:
                    unsafe = True
                    break
                route = choose_model(
                    messages,
                    available=available,
                    sticky=entry.get("sticky_route"),
                )
                entry["first_route"] = entry.get("first_route") or route
                entry["sticky_route"] = route
                entry["last_timestamp"], entry["last_rollout_id"] = order
                processed += 1
            if unsafe:
                refresh_mode = "full"
                state, processed = await _full_preview_state(
                    conn, available, rollout_bound, change_bound
                )
            else:
                cursor = await conn.execute(
                    "SELECT DISTINCT session_id,episode_index FROM episode_changes "
                    "WHERE seq>? AND seq<=?",
                    (int(state.get("episode_change_cursor") or 0), change_bound),
                )
                for change in await cursor.fetchall():
                    session_id = str(change["session_id"])
                    index = int(change["episode_index"])
                    entry = _state_entry(state, session_id, index)
                    current = await conn.execute(
                        "SELECT label FROM episodes WHERE session_id=? AND episode_index=?",
                        (session_id, index),
                    )
                    outcome = await current.fetchone()
                    entry["outcome_label"] = (
                        str(outcome["label"] or "unlabeled") if outcome else None
                    )
                    if not outcome and not entry.get("first_route"):
                        del state["sessions"][session_id][str(index)]
                        if not state["sessions"][session_id]:
                            del state["sessions"][session_id]
                state["rollout_cursor"] = rollout_bound
                state["episode_change_cursor"] = change_bound

        preview = _render_preview(state, refresh_mode, processed)
        payloads = (
            (_PREVIEW_STATE_KEY, json.dumps(state, separators=(",", ":"))),
            ("auto_policy_preview", json.dumps(preview, separators=(",", ":"))),
        )
        # Release the long-running WAL read snapshot before the brief state swap.
        await conn.commit()
        await conn.execute("BEGIN IMMEDIATE")
        await conn.executemany(
            "INSERT INTO router_settings (key,value) VALUES (?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            payloads,
        )
        await conn.execute("DELETE FROM episode_changes WHERE seq<=?", (change_bound,))
        await conn.commit()
        return preview
    except BaseException:
        if conn.in_transaction:
            await conn.rollback()
        raise
