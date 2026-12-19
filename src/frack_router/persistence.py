from __future__ import annotations

import asyncio
import gzip
import json
import os
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite

from .capture_codec import decode_json, decode_text
from .db import connect
from .keys import account_budget, add_usage_tx
from .metrics import Metrics
from .store import _encode_capture, note_episode_tx


@dataclass(frozen=True, slots=True)
class PersistenceRecord:
    rid: str
    timestamp: float
    key_id: int
    key_label: str
    model: str
    backend: str
    upstream_id: str
    stream: bool
    status: int | None
    error: str | None
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int | None
    wall_time_s: float
    request: dict[str, Any]
    response: Any
    output_text: str
    thinking_text: str
    usage: dict[str, Any] | None
    inbound: Any
    upstream_request: Any
    native: Any
    session_id: str | None
    session_affinity: str | None
    client_ip: str | None
    user_agent: str | None
    requested_model: str
    full_rollout_jsonl: bool
    route_reason: str | None = None
    route_policy_version: str | None = None
    route_candidates: tuple[str, ...] = ()
    route_attempts: tuple[dict[str, Any], ...] = ()
    route_tier: str | None = None
    route_degraded: bool = False
    decider_shadow: dict[str, Any] | None = None
    episode_index: int = 0
    route_effort: str | None = None
    route_cache_state: str | None = None
    route_streak_position: int | None = None
    route_shadow: dict[str, Any] | None = None


@dataclass(slots=True)
class _Job:
    record: PersistenceRecord
    committed: asyncio.Future[None]


@dataclass(slots=True)
class _ReservationJob:
    rid: str
    key_id: int
    prompt_tokens: int
    max_completion_tokens: int
    default_key_cap: int
    default_global_cap: int
    committed: asyncio.Future[int]


class QuotaExceeded(RuntimeError):
    def __init__(self, scope: str, remaining: int):
        self.scope = scope
        self.remaining = max(0, remaining)
        super().__init__(f"{scope} daily token cap exceeded")


_STOP = object()


class PersistenceWriter:
    def __init__(
        self,
        db_path: Path,
        archive_path: Path,
        access_path: Path,
        *,
        queue_size: int = 32,
        metrics: Metrics | None = None,
        lease_duration: float = 120,
        renew_interval: float = 30,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.db_path = db_path
        self.archive_path = archive_path
        self.access_path = access_path
        self._queue: asyncio.Queue[_Job | _ReservationJob | object] = asyncio.Queue(maxsize=queue_size)
        self._admission = asyncio.Lock()
        self._accepting = False
        self._conn: aiosqlite.Connection | None = None
        self._task: asyncio.Task[None] | None = None
        self.last_error: str | None = None
        self.lease_last_error: str | None = None
        self.metrics = metrics
        self.lease_duration = lease_duration
        self.renew_interval = renew_interval
        self.clock = clock
        self.owner_id = secrets.token_urlsafe(24)
        self._lease_conn: aiosqlite.Connection | None = None
        self._lease_task: asyncio.Task[None] | None = None
        self._lease_stop = asyncio.Event()
        self._active_leases: set[str] = set()

    async def start(self) -> None:
        self._conn = await connect(self.db_path)
        self._lease_conn = await connect(self.db_path)
        await self._sweep_expired(self._lease_conn)
        self._lease_stop.clear()
        self._lease_task = asyncio.create_task(
            self._renewal_loop(), name="frack-quota-leases"
        )
        self._accepting = True
        self._task = asyncio.create_task(self._run(), name="frack-persistence")

    async def submit(self, record: PersistenceRecord) -> None:
        started = time.monotonic()
        loop = asyncio.get_running_loop()
        future: asyncio.Future[None] = loop.create_future()
        async with self._admission:
            if not self._accepting or not self._task or self._task.done():
                raise RuntimeError("persistence writer is not accepting records")
            await self._queue.put(_Job(record, future))
        if self.metrics:
            self.metrics.observe(
                "frack_persistence_queue_wait_seconds",
                time.monotonic() - started,
                job="rollout",
            )
        await future

    async def reserve(
        self,
        *,
        rid: str,
        key_id: int,
        prompt_tokens: int,
        max_completion_tokens: int,
        default_key_cap: int,
        default_global_cap: int,
    ) -> int:
        started = time.monotonic()
        loop = asyncio.get_running_loop()
        future: asyncio.Future[int] = loop.create_future()
        job = _ReservationJob(
            rid=rid,
            key_id=key_id,
            prompt_tokens=max(0, prompt_tokens),
            max_completion_tokens=max(1, max_completion_tokens),
            default_key_cap=max(0, default_key_cap),
            default_global_cap=max(0, default_global_cap),
            committed=future,
        )
        async with self._admission:
            if not self._accepting or not self._task or self._task.done():
                raise RuntimeError("persistence writer is not accepting reservations")
            await self._queue.put(job)
        if self.metrics:
            self.metrics.observe(
                "frack_persistence_queue_wait_seconds",
                time.monotonic() - started,
                job="reservation",
            )
        return await future

    async def close(self) -> None:
        if not self._task:
            return
        async with self._admission:
            self._accepting = False
            await self._queue.put(_STOP)
        await self._queue.join()
        await self._task
        self._task = None
        self._lease_stop.set()
        if self._lease_task:
            await self._lease_task
            self._lease_task = None
        if self._lease_conn:
            await self._lease_conn.close()
            self._lease_conn = None
        if self._conn:
            await self._conn.close()
            self._conn = None

    def status(self) -> dict[str, Any]:
        return {
            "accepting": self._accepting,
            "worker_alive": bool(self._task and not self._task.done()),
            "queue_depth": self._queue.qsize(),
            "queue_capacity": self._queue.maxsize,
            "last_error": self.last_error,
            "lease_last_error": self.lease_last_error,
            "lease_worker_alive": bool(
                self._lease_task and not self._lease_task.done()
            ),
            "active_leases": len(self._active_leases),
        }

    def abandon(self, rid: str) -> None:
        was_active = rid in self._active_leases
        self._active_leases.discard(rid)
        if was_active and self.metrics:
            self.metrics.inc("frack_quota_reservations_abandoned_total")

    async def _sweep_expired(self, conn: aiosqlite.Connection) -> int:
        now = self.clock()
        cursor = await conn.execute(
            "DELETE FROM quota_reservations WHERE COALESCE(lease_expires_at,0)<=? "
            "OR EXISTS (SELECT 1 FROM rollouts WHERE rollouts.rid=quota_reservations.rid)",
            (now,),
        )
        await conn.commit()
        recovered = max(0, int(cursor.rowcount or 0))
        if recovered and self.metrics:
            self.metrics.inc("frack_quota_reservations_recovered_total", recovered)
        return recovered

    async def _renew_once(self) -> None:
        assert self._lease_conn is not None
        now = self.clock()
        active = tuple(self._active_leases)
        try:
            await self._lease_conn.execute("BEGIN IMMEDIATE")
            await self._lease_conn.execute(
                "DELETE FROM quota_reservations WHERE COALESCE(lease_expires_at,0)<=?",
                (now,),
            )
            renewed: set[str] = set()
            for rid in active:
                cursor = await self._lease_conn.execute(
                    "UPDATE quota_reservations SET lease_expires_at=? "
                    "WHERE rid=? AND owner_id=? AND lease_expires_at>?",
                    (now + self.lease_duration, rid, self.owner_id, now),
                )
                if cursor.rowcount:
                    renewed.add(rid)
            await self._lease_conn.commit()
            lost = set(active) - renewed
            self._active_leases.difference_update(lost)
            if self.metrics:
                if renewed:
                    self.metrics.inc(
                        "frack_quota_lease_renewals_total",
                        len(renewed),
                        result="success",
                    )
                if lost:
                    self.metrics.inc(
                        "frack_quota_lease_renewals_total", len(lost), result="lost"
                    )
            self.lease_last_error = None
        except Exception:
            if self._lease_conn.in_transaction:
                await self._lease_conn.rollback()
            if self.metrics:
                self.metrics.inc("frack_quota_lease_renewals_total", result="error")
            self.lease_last_error = "quota lease renewal failed"

    async def _renewal_loop(self) -> None:
        while True:
            try:
                await asyncio.wait_for(
                    self._lease_stop.wait(), timeout=self.renew_interval
                )
                return
            except TimeoutError:
                await self._renew_once()

    async def _run(self) -> None:
        await self._export_pending()
        while True:
            item = await self._queue.get()
            try:
                if item is _STOP:
                    await self._export_pending()
                    return
                assert isinstance(item, (_Job, _ReservationJob))
                operation = "reservation" if isinstance(item, _ReservationJob) else "rollout"
                started = time.monotonic()
                try:
                    if isinstance(item, _ReservationJob):
                        result = await self._reserve(item)
                    else:
                        await self._commit(item.record)
                        result = None
                except BaseException as exc:
                    if self.metrics:
                        self.metrics.observe(
                            "frack_persistence_commit_duration_seconds",
                            time.monotonic() - started,
                            operation=operation,
                            result="rejected" if isinstance(exc, QuotaExceeded) else "error",
                        )
                        if isinstance(exc, QuotaExceeded):
                            self.metrics.inc("frack_quota_rejections_total", scope=exc.scope)
                        else:
                            self.metrics.inc(
                                "frack_persistence_errors_total", operation=operation
                            )
                    if not isinstance(exc, QuotaExceeded):
                        self.last_error = f"{type(exc).__name__}: {exc}"[:500]
                    if isinstance(item, _Job):
                        self.abandon(item.record.rid)
                    if not item.committed.done():
                        item.committed.set_exception(exc)
                else:
                    if self.metrics:
                        self.metrics.observe(
                            "frack_persistence_commit_duration_seconds",
                            time.monotonic() - started,
                            operation=operation,
                            result="success",
                        )
                    self.last_error = None
                    if not item.committed.done():
                        item.committed.set_result(result)
                    if isinstance(item, _Job):
                        await self._export_pending(limit=1)
            finally:
                self._queue.task_done()

    async def _reserve(self, job: _ReservationJob) -> int:
        assert self._conn is not None
        now = self.clock()
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        await self._conn.execute("BEGIN IMMEDIATE")
        try:
            expired = await self._conn.execute(
                "DELETE FROM quota_reservations WHERE COALESCE(lease_expires_at,0)<=? "
                "OR EXISTS (SELECT 1 FROM rollouts WHERE rollouts.rid=quota_reservations.rid)",
                (now,),
            )
            if expired.rowcount and self.metrics:
                self.metrics.inc(
                    "frack_quota_reservations_recovered_total", int(expired.rowcount)
                )
            cur = await self._conn.execute(
                "SELECT id FROM api_keys WHERE id=? AND revoked=0",
                (job.key_id,),
            )
            if not await cur.fetchone():
                raise QuotaExceeded("key", 0)
            key_cap, key_used, key_reserved = await account_budget(
                self._conn, job.key_id, job.default_key_cap, now=now
            )
            cur = await self._conn.execute(
                "SELECT value FROM router_settings WHERE key='global_daily_token_cap'"
            )
            row = await cur.fetchone()
            try:
                global_cap = max(0, int(row[0])) if row else job.default_global_cap
            except (TypeError, ValueError):
                global_cap = job.default_global_cap

            async def global_available_tokens(cap: int) -> int | None:
                if not cap:
                    return None
                cur = await self._conn.execute(
                    "SELECT COALESCE(SUM(tokens), 0) FROM quota_reservations "
                    "WHERE day=? AND COALESCE(lease_expires_at,0)>?",
                    (day, now),
                )
                reserved = int((await cur.fetchone())[0] or 0)
                cur = await self._conn.execute(
                    "SELECT COALESCE(prompt_tokens + completion_tokens, 0) "
                    "FROM global_usage_daily WHERE day=?",
                    (day,),
                )
                used_row = await cur.fetchone()
                used = int(used_row[0] or 0) if used_row else 0
                return max(0, cap - used - reserved)

            key_available = None if not key_cap else max(0, key_cap - key_used - key_reserved)
            global_available = await global_available_tokens(global_cap)
            limits = [value for value in (key_available, global_available) if value is not None]
            remaining = min(limits) if limits else job.prompt_tokens + job.max_completion_tokens
            if remaining <= job.prompt_tokens:
                scope = "key" if key_available is not None and key_available <= remaining else "global"
                raise QuotaExceeded(scope, remaining)
            completion = min(job.max_completion_tokens, remaining - job.prompt_tokens)
            tokens = job.prompt_tokens + completion
            await self._conn.execute(
                "INSERT INTO quota_reservations "
                "(rid,key_id,day,tokens,created_at,owner_id,lease_expires_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (
                    job.rid,
                    job.key_id,
                    day,
                    tokens,
                    now,
                    self.owner_id,
                    now + self.lease_duration,
                ),
            )
            await self._conn.commit()
            self._active_leases.add(job.rid)
            return completion
        except BaseException:
            if self._conn.in_transaction:
                await self._conn.rollback()
            raise

    async def _commit(self, record: PersistenceRecord) -> None:
        assert self._conn is not None
        encoded = await asyncio.to_thread(
            _encode_capture,
            record.request,
            record.response,
            record.inbound,
            record.upstream_request,
            record.native,
            record.output_text,
            record.thinking_text,
        )
        req, resp, inbound, upstream, native, output, thinking = encoded
        await self._conn.execute("BEGIN IMMEDIATE")
        try:
            cur = await self._conn.execute(
                "SELECT day FROM quota_reservations WHERE rid=?",
                (record.rid,),
            )
            reservation = await cur.fetchone()
            day = (
                str(reservation["day"])
                if reservation
                else datetime.fromtimestamp(record.timestamp, timezone.utc).strftime("%Y-%m-%d")
            )
            await self._conn.execute(
                "INSERT INTO rollouts (rid,timestamp,key_id,key_label,model,backend,upstream_id,"
                "stream,status,error,prompt_tokens,completion_tokens,cached_tokens,wall_time_s,"
                "request_json,response_json,output_text,thinking_text,usage_json,client_ip,user_agent,"
                "session_id,session_affinity,inbound_json,upstream_json,native_json,requested_model,"
                "route_reason,route_policy_version,route_candidates_json,route_attempts_json,"
                "route_tier,route_degraded,decider_json,"
                "route_effort,route_cache_state,route_streak_position,route_shadow_json) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    record.rid, record.timestamp, record.key_id, record.key_label, record.model,
                    record.backend, record.upstream_id, int(record.stream), record.status, record.error,
                    record.prompt_tokens, record.completion_tokens, record.cached_tokens,
                    record.wall_time_s, req, resp, output, thinking,
                    json.dumps(record.usage) if record.usage else None, record.client_ip,
                    record.user_agent, record.session_id, record.session_affinity, inbound,
                    upstream, native, record.requested_model, record.route_reason,
                    record.route_policy_version,
                    json.dumps(record.route_candidates, separators=(",", ":")),
                    json.dumps(record.route_attempts, separators=(",", ":")),
                    record.route_tier,
                    "1" if record.route_degraded else None,
                    json.dumps(record.decider_shadow, separators=(",", ":"))
                    if record.decider_shadow else None,
                    record.route_effort,
                    record.route_cache_state,
                    None if record.route_streak_position is None else str(record.route_streak_position),
                    json.dumps(record.route_shadow, separators=(",", ":"))
                    if record.route_shadow else None,
                ),
            )
            if record.route_shadow is not None:
                shadow = record.route_shadow
                await self._conn.execute(
                    "INSERT OR REPLACE INTO auto_policy_turns (rid,timestamp,session_id,model,"
                    "prev_model,status,route_reason,prompt_tokens,cached_tokens,streak,cache_state,"
                    "effort,stage,rule,shadow_model,shadow_effort) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        record.rid, record.timestamp, record.session_id, record.model,
                        shadow.get("sticky"), record.status, record.route_reason,
                        record.prompt_tokens, record.cached_tokens, record.route_streak_position,
                        record.route_cache_state, record.route_effort, shadow.get("stage"),
                        shadow.get("rule"), shadow.get("model"), shadow.get("effort"),
                    ),
                )
            if (
                record.decider_shadow
                and record.session_id
                and record.episode_index > 0
            ):
                await self._conn.execute(
                    "INSERT INTO decider_episodes "
                    "(session_id,episode_index,observed_at,route_reason,route_tier,decider_json) "
                    "VALUES(?,?,?,?,?,?) ON CONFLICT(session_id,episode_index) DO NOTHING",
                    (
                        record.session_id,
                        record.episode_index,
                        record.timestamp,
                        record.route_reason,
                        record.route_tier,
                        json.dumps(record.decider_shadow, separators=(",", ":")),
                    ),
                )
            if record.status is None or record.status < 400:
                await add_usage_tx(
                    self._conn,
                    record.key_id,
                    day,
                    record.prompt_tokens,
                    record.completion_tokens,
                )
            if reservation:
                await self._conn.execute("DELETE FROM quota_reservations WHERE rid=?", (record.rid,))
            await note_episode_tx(
                self._conn,
                session_id=record.session_id,
                key_id=record.key_id,
                request=record.request,
                routed_model=record.model,
                requested_model=record.requested_model,
                prompt_tokens=record.prompt_tokens,
                completion_tokens=record.completion_tokens,
                status=record.status,
                ts=record.timestamp,
            )
            await self._conn.execute(
                "INSERT INTO persistence_outbox "
                "(rid,archive_required,archive_done,access_done,created_at) VALUES (?,?,?,?,?)",
                (record.rid, int(record.full_rollout_jsonl), int(not record.full_rollout_jsonl), 0, record.timestamp),
            )
            await self._conn.commit()
            self._active_leases.discard(record.rid)
        except BaseException:
            if self._conn.in_transaction:
                await self._conn.rollback()
            raise

    async def _export_pending(self, limit: int = 100) -> None:
        assert self._conn is not None
        cur = await self._conn.execute(
            "SELECT * FROM persistence_outbox WHERE archive_done=0 OR access_done=0 "
            "ORDER BY id LIMIT ?",
            (limit,),
        )
        for outbox in await cur.fetchall():
            try:
                rollout = await self._load_rollout(str(outbox["rid"]))
                if not outbox["archive_done"]:
                    line = json.dumps(self._archive_record(rollout), ensure_ascii=False, separators=(",", ":"))
                    await self._export_file(outbox, "archive", self.archive_path, line, gzip_member=True)
                if not outbox["access_done"]:
                    line = json.dumps(self._access_record(rollout), ensure_ascii=False, separators=(",", ":"))
                    await self._export_file(outbox, "access", self.access_path, line, gzip_member=False)
                await self._conn.execute(
                    "DELETE FROM persistence_outbox WHERE id=? AND archive_done=1 AND access_done=1",
                    (outbox["id"],),
                )
                await self._conn.commit()
            except Exception as exc:
                self.last_error = f"archive export: {type(exc).__name__}: {exc}"[:500]
                if self.metrics:
                    self.metrics.inc(
                        "frack_persistence_errors_total", operation="outbox_export"
                    )
                await self._conn.execute(
                    "UPDATE persistence_outbox SET attempts=attempts+1,last_error=? WHERE id=?",
                    (self.last_error, outbox["id"]),
                )
                await self._conn.commit()

    async def _export_file(
        self,
        outbox: aiosqlite.Row,
        sink: str,
        path: Path,
        line: str,
        *,
        gzip_member: bool,
    ) -> None:
        assert self._conn is not None
        offset_name = f"{sink}_offset"
        done_name = f"{sink}_done"
        offset = outbox[offset_name]
        if offset is None:
            offset = await asyncio.to_thread(lambda: path.stat().st_size if path.exists() else 0)
            await self._conn.execute(
                f"UPDATE persistence_outbox SET {offset_name}=? WHERE id=?",
                (offset, outbox["id"]),
            )
            await self._conn.commit()
        payload = line.encode("utf-8") + b"\n"
        if gzip_member:
            payload = gzip.compress(payload, compresslevel=6, mtime=0)
        await asyncio.to_thread(self._append_at, path, int(offset), payload)
        await self._conn.execute(
            f"UPDATE persistence_outbox SET {done_name}=1,last_error=NULL WHERE id=?",
            (outbox["id"],),
        )
        await self._conn.commit()
        if self.metrics:
            self.metrics.inc(
                "frack_persistence_outbox_exports_total", sink=sink, result="success"
            )

    @staticmethod
    def _append_at(path: Path, offset: int, payload: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        mode = "r+b" if path.exists() else "w+b"
        with path.open(mode) as handle:
            handle.seek(0, os.SEEK_END)
            if handle.tell() < offset:
                raise OSError(f"{path} is shorter than recorded offset {offset}")
            handle.truncate(offset)
            handle.seek(offset)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())

    async def _load_rollout(self, rid: str) -> dict[str, Any]:
        assert self._conn is not None
        cur = await self._conn.execute("SELECT * FROM rollouts WHERE rid=?", (rid,))
        row = await cur.fetchone()
        if not row:
            raise RuntimeError(f"missing rollout {rid}")
        data = dict(row)
        for field in ("request_json", "response_json", "inbound_json", "upstream_json", "native_json"):
            data[field] = decode_json(data.get(field)) if data.get(field) is not None else None
        data["output_text"] = decode_text(data.get("output_text")) or ""
        data["thinking_text"] = decode_text(data.get("thinking_text")) or ""
        data["usage"] = json.loads(data["usage_json"]) if data.get("usage_json") else None
        data["route_candidates"] = (
            json.loads(data["route_candidates_json"])
            if data.get("route_candidates_json")
            else []
        )
        data["route_attempts"] = (
            json.loads(data["route_attempts_json"])
            if data.get("route_attempts_json")
            else []
        )
        return data

    @staticmethod
    def _archive_record(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "rid": row["rid"], "timestamp": row["timestamp"], "key_id": row["key_id"],
            "key_label": row["key_label"], "model": row["model"], "backend": row["backend"],
            "upstream_id": row["upstream_id"], "stream": bool(row["stream"]),
            "status": row["status"], "error": row["error"], "prompt_tokens": row["prompt_tokens"],
            "completion_tokens": row["completion_tokens"], "cached_tokens": row["cached_tokens"],
            "wall_time_s": row["wall_time_s"], "client_ip": row["client_ip"],
            "user_agent": row["user_agent"], "request": row["request_json"],
            "response": row["response_json"], "output_text": row["output_text"],
            "thinking_text": row["thinking_text"], "usage": row["usage"],
            "session_id": row["session_id"], "session_affinity": row["session_affinity"],
            "inbound": row["inbound_json"], "upstream_request": row["upstream_json"],
            "native": row["native_json"], "requested_model": row["requested_model"],
            "route_reason": row["route_reason"],
            "route_policy_version": row["route_policy_version"],
            "route_candidates": row["route_candidates"],
            "route_attempts": row["route_attempts"],
        }

    @staticmethod
    def _access_record(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "ts": row["timestamp"], "rid": row["rid"], "key_id": row["key_id"],
            "key_label": row["key_label"], "model": row["model"], "backend": row["backend"],
            "status": row["status"], "prompt_tokens": row["prompt_tokens"],
            "completion_tokens": row["completion_tokens"], "wall_time_s": row["wall_time_s"],
            "error": row["error"], "client_ip": row["client_ip"],
            "user_agent": row["user_agent"], "session_id": row["session_id"],
            "requested_model": row["requested_model"], "route_reason": row["route_reason"],
            "route_policy_version": row["route_policy_version"],
            "route_attempts": row["route_attempts"],
        }
