from __future__ import annotations

import asyncio
import gzip
import json
import re
import time
import uuid
import zlib
from pathlib import Path
from typing import Any

import aiosqlite

from .capture_codec import decode_json, decode_text, encode_json, encode_text


def new_rid() -> str:
    return uuid.uuid4().hex[:12]


# An inline base64 payload is transport, not prose. It costs the vendor's fixed
# per-image tile price no matter how many characters it took to carry, so
# charging it at chars/4 inflated a 297k-token request to 718k and made every
# model on the ladder look too small to hold the prompt.
#
# Matching only `data:...;base64,` was not enough: the Anthropic wire sends
# {"type":"base64","media_type":...,"data":"iVBOR..."} with no `data:` prefix,
# and URL-safe base64 uses -/_ outside the standard alphabet. Both kept the
# original over-count on their own code paths. Match the payload itself, in
# either alphabet, wherever it appears.
_B64_RUN = re.compile(r"[A-Za-z0-9+/=_-]{2048,}")
# Least squares over 4k served rollouts puts a vision tile near 14k tokens once
# text is charged at chars/4. Rounded up: over-reserving a little is cheap, but
# under-reserving lets a real prompt overflow the window we selected for it.
IMAGE_TOKENS = 16_000
# Shortest run we treat as an opaque blob rather than prose.
BLOB_MIN_CHARS = 2048
# Encoded binary is near-uniform over its 64-character alphabet, so any real
# sample is highly diverse. Long runs of low diversity ("xxxx...", a hex dump,
# an ASCII-art rule) are *not* payloads, and collapsing them to a flat
# per-image price would under-count the prompt -- the dangerous direction,
# because it picks a window too small for the request.
BLOB_MIN_DISTINCT = 32


def _blob_tokens(match: re.Match) -> str:
    run = match.group(0)
    if len(set(run[:4096])) < BLOB_MIN_DISTINCT:
        return run  # not encoded binary; keep charging it as text
    return "\0" * (IMAGE_TOKENS * 4)  # priced at the flat per-image rate


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    if len(text) >= BLOB_MIN_CHARS:
        text = _B64_RUN.sub(_blob_tokens, text)
    return max(1, len(text) // 4)


def _append(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _append_gzip(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "at", encoding="utf-8", compresslevel=6) as f:
        f.write(line + "\n")


def _encode_capture(
    request: Any,
    response: Any,
    inbound: Any,
    upstream_request: Any,
    native: Any,
    output_text: str,
    thinking_text: str,
) -> tuple[bytes, bytes | None, bytes | None, bytes | None, bytes | None, bytes, bytes]:
    return (
        encode_json(request) or encode_json({}),
        encode_json(response),
        encode_json(inbound),
        encode_json(upstream_request),
        encode_json(native),
        encode_text(output_text) or encode_text(""),
        encode_text(thinking_text) or encode_text(""),
    )


async def save_rollout(
    conn: aiosqlite.Connection,
    jsonl_path: Path,
    access_log_path: Path,
    *,
    rid: str,
    key_id: int | None,
    key_label: str | None,
    model: str,
    backend: str,
    upstream_id: str,
    stream: bool,
    status: int | None,
    error: str | None,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    cached_tokens: int | None,
    wall_time_s: float,
    request: dict,
    response: Any,
    output_text: str,
    usage: dict | None,
    thinking_text: str = "",
    requested_model: str = "",
    inbound: Any = None,
    upstream_request: Any = None,
    native: Any = None,
    session_id: str | None = None,
    session_affinity: str | None = None,
    client_ip: str | None = None,
    user_agent: str | None = None,
    full_rollout_jsonl: bool = True,
    aborted: bool = False,
) -> None:
    ts = time.time()
    (
        req_json,
        resp_json,
        inbound_json,
        upstream_json,
        native_json,
        output_blob,
        thinking_blob,
    ) = await asyncio.to_thread(
        _encode_capture,
        request,
        response,
        inbound,
        upstream_request,
        native,
        output_text,
        thinking_text,
    )
    if error and aborted:
        error = f"client aborted; {error}"
    elif aborted:
        error = "client aborted"

    await conn.execute(
        "INSERT INTO rollouts (rid, timestamp, key_id, key_label, model, backend, "
        "upstream_id, stream, status, error, prompt_tokens, completion_tokens, "
        "cached_tokens, wall_time_s, request_json, response_json, output_text, thinking_text, "
        "usage_json, client_ip, user_agent, session_id, session_affinity, inbound_json, "
        "upstream_json, native_json, requested_model) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            rid, ts, key_id, key_label, model, backend, upstream_id,
            1 if stream else 0, status, error, prompt_tokens, completion_tokens,
            cached_tokens, wall_time_s, req_json, resp_json, output_blob, thinking_blob,
            json.dumps(usage) if usage else None, client_ip, user_agent,
            session_id, session_affinity, inbound_json, upstream_json, native_json,
            requested_model or model,
        ),
    )
    await conn.commit()

    access = {
        "ts": ts, "rid": rid, "key_id": key_id, "key_label": key_label, "model": model,
        "backend": backend, "status": status, "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens, "wall_time_s": wall_time_s,
        "error": error, "client_ip": client_ip, "user_agent": user_agent,
        "session_id": session_id,
    }
    if full_rollout_jsonl:
        record = {
            "rid": rid, "timestamp": ts, "key_id": key_id, "key_label": key_label,
            "model": model, "backend": backend, "upstream_id": upstream_id, "stream": stream,
            "status": status, "error": error, "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens, "cached_tokens": cached_tokens,
            "wall_time_s": wall_time_s, "client_ip": client_ip, "user_agent": user_agent,
            "request": request, "response": response,
            "output_text": output_text, "thinking_text": thinking_text, "usage": usage,
            "session_id": session_id, "session_affinity": session_affinity,
            "inbound": inbound, "upstream_request": upstream_request, "native": native,
            "requested_model": requested_model or model,
        }
        line = await asyncio.to_thread(json.dumps, record, ensure_ascii=False)
        await asyncio.to_thread(_append_gzip, jsonl_path, line)
    await asyncio.to_thread(_append, access_log_path, json.dumps(access, ensure_ascii=False))


async def list_rollouts(
    conn: aiosqlite.Connection, *, limit: int = 50, key_id: int | None = None
) -> list[dict]:
    sql = (
        "SELECT id, rid, timestamp, key_id, key_label, model, backend, status, "
        "prompt_tokens, completion_tokens, wall_time_s, error, client_ip FROM rollouts"
    )
    params: list[Any] = []
    if key_id is not None:
        sql += " WHERE key_id = ?"
        params.append(key_id)
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    cur = await conn.execute(sql, params)
    rows = await cur.fetchall()
    return [dict(r) for r in rows]


async def get_rollout(conn: aiosqlite.Connection, rid: str) -> dict | None:
    cur = await conn.execute("SELECT * FROM rollouts WHERE rid = ? OR id = ?", (rid, rid))
    row = await cur.fetchone()
    if not row:
        return None
    data = dict(row)
    for field in (
        "request_json",
        "response_json",
        "usage_json",
        "inbound_json",
        "upstream_json",
        "native_json",
        "route_candidates_json",
        "route_attempts_json",
    ):
        if data.get(field):
            try:
                data[field] = decode_json(data[field])
            except (TypeError, ValueError, zlib.error):
                pass
    for field in ("output_text", "thinking_text"):
        data[field] = decode_text(data.get(field)) or ""
    return data


async def model_usage(conn: aiosqlite.Connection) -> list[dict]:
    cur = await conn.execute(
        "SELECT model, "
        "SUM(CASE WHEN date(timestamp, 'unixepoch') = date('now') "
        "AND (status IS NULL OR status < 400) "
        "THEN COALESCE(prompt_tokens, 0) + COALESCE(completion_tokens, 0) ELSE 0 END) AS tokens_today, "
        "SUM(CASE WHEN status IS NULL OR status < 400 "
        "THEN COALESCE(prompt_tokens, 0) + COALESCE(completion_tokens, 0) ELSE 0 END) AS tokens_total, "
        "SUM(CASE WHEN date(timestamp, 'unixepoch') = date('now') "
        "AND (status IS NULL OR status < 400) THEN 1 ELSE 0 END) AS requests_today "
        "FROM rollouts WHERE model IS NOT NULL AND model != '' "
        "GROUP BY model"
    )
    return [
        {
            "model": row["model"],
            "tokens_today": int(row["tokens_today"] or 0),
            "tokens_total": int(row["tokens_total"] or 0),
            "requests_today": int(row["requests_today"] or 0),
        }
        for row in await cur.fetchall()
    ]


async def note_episode(
    conn: aiosqlite.Connection,
    *,
    session_id: str | None,
    key_id: int | None,
    request: dict | None,
    routed_model: str,
    requested_model: str,
    prompt_tokens: int,
    completion_tokens: int,
    status: int | None,
    ts: float,
) -> None:
    await note_episode_tx(
        conn,
        session_id=session_id,
        key_id=key_id,
        request=request,
        routed_model=routed_model,
        requested_model=requested_model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        status=status,
        ts=ts,
    )
    await conn.commit()


async def note_episode_tx(
    conn: aiosqlite.Connection,
    *,
    session_id: str | None,
    key_id: int | None,
    request: dict | None,
    routed_model: str,
    requested_model: str,
    prompt_tokens: int,
    completion_tokens: int,
    status: int | None,
    ts: float,
) -> None:
    if not session_id:
        return
    from .auto_route import (
        current_episode_messages,
        is_correction,
        label_from_messages,
        opening_user_text,
        user_episode_index,
    )
    from .request_view import request_messages

    messages = request_messages(request) if isinstance(request, dict) else []
    ep = user_episode_index(messages if isinstance(messages, list) else [])
    messages = messages if isinstance(messages, list) else []
    label, confidence, reason = label_from_messages(current_episode_messages(messages), status)
    await conn.execute(
        "INSERT INTO episodes (session_id, episode_index, key_id, started_at, ended_at, "
        "requested_model, routed_model, prompt_tokens, completion_tokens, requests, "
        "label, confidence, reason) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?) "
        "ON CONFLICT(session_id, episode_index) DO UPDATE SET "
        "ended_at = excluded.ended_at, "
        "requested_model = excluded.requested_model, "
        "routed_model = excluded.routed_model, "
        "prompt_tokens = prompt_tokens + excluded.prompt_tokens, "
        "completion_tokens = completion_tokens + excluded.completion_tokens, "
        "requests = requests + 1, "
        "label = CASE WHEN excluded.confidence > 0 THEN excluded.label ELSE label END, "
        "confidence = CASE WHEN excluded.confidence > 0 THEN excluded.confidence ELSE confidence END, "
        "reason = CASE WHEN excluded.confidence > 0 THEN excluded.reason ELSE reason END",
        (
            session_id, ep, key_id, ts, ts, requested_model, routed_model,
            int(prompt_tokens or 0), int(completion_tokens or 0), 1,
            label, confidence, reason,
        ),
    )
    if ep > 1 and is_correction(opening_user_text(messages)):
        await conn.execute(
            "UPDATE episodes SET label = 'correction', confidence = 0.8, "
            "reason = 'next user turn is an explicit correction' "
            "WHERE session_id = ? AND episode_index = ?",
            (session_id, ep - 1),
        )
