from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import secrets
import time
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .backends.openai_compat import PASSTHROUGH_HEADERS
from .catalog import (
    CatalogManager,
    list_openai_models,
    opencode_provider_block,
    well_known_opencode,
)
from .auto_route import is_auto
from .config import Settings, load_settings
from .archive import archive_loop
from .client_identity import ClientIdentity, load_learned_floors
from .db import connect, wal_status
from .decider import DeciderClient
from .device_login import DeviceLogins
from .episodes import auto_episode_summary, refresh_auto_policy_preview
from .policy_report import auto_policy_report
from .efficiency import report as efficiency_report
from .traffic import report as traffic_report
from .local_cache import poll_local_caches
from .maintenance import checkpoint_loop
from .keys import (
    ApiKey,
    account_budget,
    assign_key_account,
    create_key,
    daily_reserved,
    daily_usage,
    get_by_raw,
    get_global_daily_token_cap,
    global_daily_reserved,
    global_daily_usage,
    list_account_quotas,
    list_keys,
    reset_account_daily_usage,
    reset_daily_usage,
    reset_global_daily_usage,
    revoke,
    rotate_key,
    set_account_daily_token_cap,
    set_daily_token_cap,
    set_global_daily_token_cap,
)
from .metrics import Metrics, MetricsMiddleware
from .oauth import OauthStore
from .persistence import PersistenceWriter
from .proxy import RequestError, Router, openai_error
from .quota import QuotaTracker
from .store import model_usage

log = logging.getLogger("frack_router.app")


def _bearer(header: str | None) -> str:
    if not header:
        return ""
    if header.lower().startswith("bearer "):
        return header[7:].strip()
    return header.strip()


def _client_ip(request: Request) -> str | None:
    # Only loopback can reach us; the X-Forwarded-For we see is set by lab Caddy
    # (trusted_proxies restricted to the edge), so the first hop is the client.
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()[:64]
    return request.client.host if request.client else None


async def _read_json_body(request: Request, limit: int) -> dict[str, Any]:
    length = request.headers.get("content-length")
    if length and length.isdigit() and int(length) > limit:
        raise RequestError("request body too large", status=413, code="request_too_large")
    chunks = bytearray()
    async for chunk in request.stream():
        chunks.extend(chunk)
        if len(chunks) > limit:
            raise RequestError("request body too large", status=413, code="request_too_large")
    try:
        body = json.loads(chunks.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise RequestError("invalid JSON body") from exc
    if not isinstance(body, dict):
        raise RequestError("request body must be a JSON object")
    return body


def create_app(
    settings: Settings | None = None,
    transport: httpx.BaseTransport | httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    settings = settings or load_settings()
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        conn = await connect(settings.db_path)
        persistence = PersistenceWriter(
            settings.db_path,
            settings.jsonl_path,
            settings.access_log_path,
            queue_size=settings.persistence_queue_size,
            metrics=metrics,
        )
        await persistence.start()
        client_kwargs: dict = {
            "timeout": httpx.Timeout(600.0, connect=30.0),
            "limits": httpx.Limits(max_connections=64, max_keepalive_connections=16),
        }
        if transport is not None:
            client_kwargs["transport"] = transport
        client = httpx.AsyncClient(**client_kwargs)
        identity = ClientIdentity(
            claude_version=settings.claude_version,
            grok_version=settings.grok_version,
            opencode_version=settings.opencode_version,
        )
        await load_learned_floors(conn, identity)
        oauth = (
            OauthStore(settings.oauth_file, client, dict(settings.oauth_fallbacks), identity=identity)
            if settings.oauth_file
            else None
        )
        catalog = CatalogManager(settings, client)
        app.state.settings = settings
        app.state.conn = conn
        app.state.client = client
        app.state.oauth = oauth
        app.state.catalog = catalog
        app.state.persistence = persistence
        app.state.metrics = metrics
        app.state.quota = QuotaTracker(
            conn, client, oauth,
            google_backend=settings.backends.get("antigravity"),
            budgets={
                name: spec.budget_usd
                for name, spec in settings.backends.items()
                if spec.budget_usd
            },
        )
        await app.state.quota.ensure_prepaid_baselines()
        await app.state.quota.reconcile_refusal("xai", "xai")
        app.state.local_cache = {}
        cache_stop = asyncio.Event()
        cache_task = asyncio.create_task(
            poll_local_caches(settings, client, metrics, app.state.local_cache, cache_stop)
        )
        checkpoint_stop = asyncio.Event()
        checkpoint_task = asyncio.create_task(
            checkpoint_loop(conn, settings.db_path, checkpoint_stop)
        )
        archive_stop = asyncio.Event()
        archive_task = asyncio.create_task(
            archive_loop(settings.db_path, archive_stop)
        )
        app.state.efficiency_cache = {"at": 0.0, "body": None}
        await catalog.start()
        decider = DeciderClient(settings.decider_url, client) if settings.decider_url else None
        app.state.router = Router(
            settings,
            conn,
            client,
            catalog,
            persistence=persistence,
            oauth=oauth,
            metrics=metrics,
            quota=app.state.quota,
            identity=identity,
            decider=decider,
        )
        try:
            yield
        finally:
            cache_stop.set()
            checkpoint_stop.set()
            archive_stop.set()
            cache_task.cancel()
            checkpoint_task.cancel()
            archive_task.cancel()
            for task in (cache_task, checkpoint_task, archive_task):
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            metrics.set("frack_shutdown_in_progress", 1)
            shutdown_started = time.monotonic()
            failed = False
            for component, close in (
                ("persistence", persistence.close),
                ("catalog", catalog.close),
                ("http_client", client.aclose),
                ("database", conn.close),
            ):
                try:
                    await close()
                except Exception:
                    failed = True
                    metrics.inc("frack_shutdown_errors_total", component=component)
                    log.exception("failed to close %s", component)
            result = "error" if failed else "success"
            metrics.inc("frack_shutdown_total", result=result)
            metrics.observe(
                "frack_shutdown_duration_seconds",
                time.monotonic() - shutdown_started,
                result=result,
            )
            metrics.set("frack_shutdown_in_progress", 0)

    app = FastAPI(
        title="Fracktron LLM router",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.add_middleware(MetricsMiddleware, metrics=metrics)
    app.state.devices = DeviceLogins()

    @app.exception_handler(RequestError)
    async def _request_error(request: Request, exc: RequestError):
        error = openai_error(str(exc), exc.code)
        if request.url.path == "/v1/messages":
            error = {"type": "error", "error": {"type": exc.code, "message": str(exc)}}
        return JSONResponse(
            error,
            status_code=exc.status,
            headers=exc.headers,
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException):
        code = {401: "authentication_error", 403: "permission_error", 404: "not_found"}.get(
            exc.status_code, "error"
        )
        return JSONResponse(openai_error(str(exc.detail), code), status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError):
        return JSONResponse(openai_error("invalid request"), status_code=400)

    async def _auth_key(authorization: str | None) -> ApiKey:
        raw = _bearer(authorization)
        if not raw:
            raise HTTPException(401, "missing API key")
        key = await get_by_raw(app.state.conn, raw)
        if not key:
            raise HTTPException(401, "invalid or revoked API key")
        return key

    async def _require_admin(authorization: str | None, x_admin_token: str | None) -> None:
        token = app.state.settings.admin_token
        if token and x_admin_token and secrets.compare_digest(x_admin_token, token):
            return
        raw = _bearer(authorization)
        key = await get_by_raw(app.state.conn, raw) if raw else None
        if key and key.is_admin:
            return
        raise HTTPException(401, "admin required")

    def _health_status() -> dict:
        persistence = app.state.persistence.status()
        return {
            "ok": persistence["worker_alive"],
            "catalog": app.state.catalog.status(),
            "persistence": persistence,
            "routing": app.state.router.routing_status(),
            "client_identity": {
                "claude": app.state.router.identity.claude_version,
                "grok": app.state.router.identity.grok_version,
            },
            "local_cache": getattr(app.state, "local_cache", {}),
            "storage": wal_status(app.state.settings.db_path),
            "oauth": app.state.oauth.snapshot() if app.state.oauth else [],
        }

    @app.get("/healthz")
    async def healthz():
        return {"ok": app.state.persistence.status()["worker_alive"]}

    @app.get("/admin/health")
    async def admin_health(
        authorization: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ):
        await _require_admin(authorization, x_admin_token)
        return _health_status()

    @app.get("/metrics")
    async def prometheus_metrics():
        persistence = app.state.persistence.status()
        metrics.set("frack_persistence_queue_depth", persistence["queue_depth"])
        metrics.set("frack_persistence_queue_capacity", persistence["queue_capacity"])
        metrics.set("frack_persistence_worker_up", int(persistence["worker_alive"]))
        cursor = await app.state.conn.execute(
            "SELECT COUNT(*), COALESCE(MAX(0, strftime('%s','now') - MIN(created_at)), 0) "
            "FROM quota_reservations WHERE COALESCE(lease_expires_at,0)>strftime('%s','now')"
        )
        reservations, reservation_age = await cursor.fetchone()
        metrics.set("frack_quota_reservations_active", int(reservations))
        metrics.set("frack_quota_oldest_reservation_age_seconds", float(reservation_age))
        cursor = await app.state.conn.execute(
            "SELECT COUNT(*), COALESCE(MIN(lease_expires_at)-strftime('%s','now'),0) "
            "FROM quota_reservations WHERE COALESCE(lease_expires_at,0)>strftime('%s','now')"
        )
        _, nearest_expiry = await cursor.fetchone()
        metrics.set("frack_quota_nearest_lease_expiry_seconds", float(nearest_expiry))
        cursor = await app.state.conn.execute(
            "SELECT COUNT(*), COALESCE(MAX(0, strftime('%s','now') - MIN(created_at)), 0) "
            "FROM persistence_outbox"
        )
        pending, outbox_age = await cursor.fetchone()
        metrics.set("frack_persistence_outbox_pending", int(pending))
        metrics.set("frack_persistence_outbox_oldest_age_seconds", float(outbox_age))
        active = app.state.router.routing_status()["cooldowns"]
        for backend in app.state.router.backends:
            metrics.set(
                "frack_backend_cooldown_seconds",
                int((active.get(backend) or {}).get("retry_after") or 0),
                backend=backend,
            )
        for scope, state in active.items():
            if state.get("scope") == "model":
                backend, _, model = scope.partition("/")
                metrics.set(
                    "frack_model_cooldown_seconds",
                    int(state.get("retry_after") or 0),
                    backend=backend,
                    model=model,
                )
        if app.state.oauth:
            for record in app.state.oauth.snapshot():
                metrics.set(
                    "frack_oauth_expires_in_seconds",
                    float(record["expires_in_s"]),
                    provider=record["provider"],
                )
                metrics.set(
                    "frack_oauth_refresh_failing",
                    int(bool(record.get("refresh_failing"))),
                    provider=record["provider"],
                )
        return Response(
            metrics.render(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get("/.well-known/opencode")
    async def well_known(request: Request):
        snapshot = app.state.catalog.snapshot
        document = well_known_opencode(app.state.settings, snapshot)
        encoded = json.dumps(document, separators=(",", ":"), sort_keys=True).encode()
        etag = f'"{hashlib.sha256(encoded).hexdigest()}"'
        headers = {"Cache-Control": "no-cache", "ETag": etag}
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers=headers)
        return JSONResponse(document, headers=headers)

    def _device_text(request: Request) -> bool:
        return "text/plain" in (request.headers.get("accept") or "")

    @app.post("/auth/device")
    async def auth_device(request: Request):
        base = f"{app.state.settings.account_origin.rstrip('/')}/account/opencode/approve"
        started = app.state.devices.start(base, client_ip=_client_ip(request) or "")
        if started is None:
            raise HTTPException(429, "too many login attempts")
        if _device_text(request):
            body = (
                f"user_code {started['user_code']}\n"
                f"device_code {started['device_code']}\n"
                f"url {started['verification_uri_complete']}\n"
                f"interval {started['interval']}\n"
                f"expires_in {started['expires_in']}\n"
            )
            return PlainTextResponse(body, headers={"Cache-Control": "no-store"})
        return JSONResponse(started, headers={"Cache-Control": "no-store"})

    @app.get("/auth/device/poll")
    async def auth_device_poll(request: Request, device_code: str = ""):
        result = app.state.devices.poll(device_code)
        if _device_text(request):
            return PlainTextResponse(result + "\n", headers={"Cache-Control": "no-store"})
        if result.startswith("frk_"):
            payload = {"status": "approved", "key": result}
        else:
            payload = {"status": "slow_down" if result == "slow" else result}
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    @app.post("/admin/device/approve")
    async def admin_device_approve(
        request: Request,
        authorization: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ):
        await _require_admin(authorization, x_admin_token)
        body = await _read_json_body(request, 64 * 1024)
        user_code = str(body.get("user_code") or "").strip().upper()
        raw = str(body.get("key") or "")
        if not raw.startswith("frk_"):
            raise HTTPException(400, "invalid key")
        found = await get_by_raw(app.state.conn, raw)
        if not found or found.revoked:
            raise HTTPException(400, "unknown key")
        result = app.state.devices.approve(user_code, raw)
        if result != "ok":
            raise HTTPException(404, result)
        return {"ok": True}

    @app.get("/v1/models")
    async def models(authorization: str | None = Header(default=None)):
        key = await _auth_key(authorization)
        snapshot = app.state.catalog.snapshot
        return list_openai_models(snapshot, allowed=key.models, include_admin=key.is_admin, owner=key.auth_user_id)

    @app.get("/v1/usage")
    async def usage(authorization: str | None = Header(default=None)):
        key = await _auth_key(authorization)
        cap, used, reserved = await account_budget(
            app.state.conn, key.id, app.state.settings.default_daily_token_cap
        )
        remaining = max(0, cap - used - reserved) if cap else None
        return {
            "object": "usage",
            "label": key.label,
            "prefix": key.prefix,
            "tokens_today": used,
            "reserved_tokens": reserved,
            "daily_token_cap": cap,
            "remaining": remaining,
            "resets": "utc_midnight",
        }

    @app.get("/v1/opencode-config")
    async def opencode_config(authorization: str | None = Header(default=None)):
        key = await _auth_key(authorization)
        snapshot = app.state.catalog.snapshot
        return opencode_provider_block(app.state.settings, snapshot, allowed=key.models, owner=key.auth_user_id)

    @app.post("/v1/responses")
    @app.post("/v1/messages")
    @app.post("/v1/chat/completions")
    async def chat_completions(
        request: Request,
        authorization: str | None = Header(default=None),
        user_agent: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
    ):
        if request.url.path == "/v1/messages" and not authorization and x_api_key:
            authorization = f"Bearer {x_api_key}"
        key = await _auth_key(authorization)
        body = await _read_json_body(request, app.state.settings.max_body_bytes)
        router: Router = app.state.router
        passthrough = {
            k: request.headers[k][:200] for k in PASSTHROUGH_HEADERS if request.headers.get(k)
        }
        if request.url.path == "/v1/messages" and request.headers.get("anthropic-beta"):
            passthrough["anthropic-beta"] = request.headers["anthropic-beta"][:2000]
        if not passthrough.get("user-agent", "").startswith("opencode/"):
            passthrough["user-agent"] = app.state.settings.user_agent
        result, meta = await router.complete(
            key,
            body,
            client_ip=_client_ip(request),
            user_agent=(user_agent or "")[:200],
            client_headers=passthrough,
            protocol={"/v1/responses": "responses", "/v1/messages": "anthropic"}.get(request.url.path, "chat"),
        )
        headers = {
            **result.headers,
            "X-Frack-Request-Id": meta["rid"],
            "X-Frack-Backend": meta["spec"].backend,
            "X-Frack-Model": meta["spec"].id,
            # Out-of-band so a degraded answer is visible without ever being
            # written into the conversation the model sees.
            **({"X-Frack-Tier": meta["route_tier"]} if meta.get("route_tier") else {}),
            **({"X-Frack-Degraded": "true"} if meta.get("route_degraded") else {}),
            "Cache-Control": "no-store",
        }
        if result.stream is None:
            return JSONResponse(result.json_body or {}, status_code=result.status, headers=headers)

        async def stream():
            finished = False
            try:
                async for chunk in result.stream:
                    yield chunk
                finished = True
            finally:
                await router.persist(meta, result, aborted=not finished)

        return StreamingResponse(
            stream(),
            status_code=result.status,
            media_type="text/event-stream",
            headers={**headers, "X-Accel-Buffering": "no"},
        )

    @app.get("/admin/live-requests")
    async def admin_live_requests(
        authorization: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ):
        await _require_admin(authorization, x_admin_token)
        from .live_requests import snapshot
        return JSONResponse(snapshot(app.state.router), headers={"Cache-Control": "no-store"})

    @app.get("/admin/efficiency")
    async def admin_efficiency(
        hours: int = 24,
        authorization: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ):
        await _require_admin(authorization, x_admin_token)
        hours = min(24 * 14, max(1, hours))
        cache = app.state.efficiency_cache
        now = time.time()
        if cache["body"] is not None and cache.get("hours") == hours and now - cache["at"] < 60:
            return cache["body"]
        body = await efficiency_report(app.state.conn, hours=hours)
        body["storage"] = wal_status(app.state.settings.db_path)
        body["local_cache"] = getattr(app.state, "local_cache", {})
        app.state.efficiency_cache = {"at": now, "hours": hours, "body": body}
        return body

    @app.get("/admin/traffic")
    async def admin_traffic(
        days: int = 30,
        authorization: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ):
        await _require_admin(authorization, x_admin_token)
        if days not in (0, 30, 90):
            raise RequestError("days must be 0 (all), 30, or 90")
        return await traffic_report(app.state.conn, days=days)

    @app.get("/admin/quota")
    async def admin_quota(
        refresh: bool = True,
        authorization: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ):
        await _require_admin(authorization, x_admin_token)
        # Lazy pull on view: the plan is also spent outside this proxy, and a
        # window can reset while we are idle. Cached, so refreshing is cheap.
        if refresh:
            # Vendor pulls take seconds. The page shows the last snapshot and
            # the next load picks up the refresh.
            async def _refresh_plans() -> None:
                await asyncio.gather(
                    *(app.state.quota.refresh(provider) for provider in ("anthropic", "openai", "xai")),
                    return_exceptions=True,
                )
            asyncio.create_task(_refresh_plans())
            # Populate Google on the first visit too; subsequent views use
            # the tracker's bounded 60-second cache.
            await app.state.quota.refresh("antigravity")
        snapshot = await app.state.quota.snapshot()
        snapshot["oauth"] = app.state.oauth.snapshot() if app.state.oauth else []
        return snapshot

    @app.get("/admin/plan-burn")
    async def admin_plan_burn(
        provider: str = "anthropic",
        window: str = "seven_day",
        hours: int = 168,
        authorization: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ):
        await _require_admin(authorization, x_admin_token)
        return await app.state.quota.burn_analysis(provider, window, hours)

    @app.get("/admin/cache-usage")
    async def cache_usage(
        hours: int = 24,
        authorization: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ):
        await _require_admin(authorization, x_admin_token)
        since = time.time() - min(24 * 30, max(1, hours)) * 3600
        cursor = await app.state.conn.execute(
            "SELECT model,key_label,session_id,status,error,prompt_tokens,completion_tokens,"
            "cached_tokens,usage_json,route_attempts_json,timestamp FROM rollouts "
            "WHERE timestamp>=? ORDER BY timestamp", (since,),
        )
        groups = {}
        async for row in cursor:
            group_id = (row["model"], row["key_label"], row["session_id"])
            group = groups.setdefault(group_id, {
                "model": row["model"], "key_label": row["key_label"], "session_id": row["session_id"],
                "requests": 0, "errors": 0, "reported_prompt_tokens": 0,
                "reported_completion_tokens": 0, "cache_read_tokens": 0,
                "cache_creation_tokens": 0, "cache_usage_reports": 0,
                "unreported_usage_requests": 0, "tool_continuations": 0,
                "parent_session_id": None,
            })
            group["requests"] += 1
            group["errors"] += int(bool(row["error"]) or (row["status"] or 0) >= 400)
            group["last_at"] = row["timestamp"]
            usage = json.loads(row["usage_json"] or "null") or {}
            if "prompt_tokens" in usage:
                group["reported_prompt_tokens"] += int(usage["prompt_tokens"] or 0)
                group["reported_completion_tokens"] += int(usage.get("completion_tokens") or 0)
                details = usage.get("prompt_tokens_details") or {}
                cached = details.get("cached_tokens", usage.get("cached_tokens"))
                if cached is not None:
                    group["cache_usage_reports"] += 1
                    group["cache_read_tokens"] += int(cached or 0)
                group["cache_creation_tokens"] += int(details.get("cache_creation_tokens") or 0)
            else:
                group["unreported_usage_requests"] += 1
            attempts = json.loads(row["route_attempts_json"] or "[]")
            if attempts:
                group["tool_continuations"] += int(attempts[0].get("trigger") == "tool_continuation")
                group["parent_session_id"] = attempts[0].get("parent_session_id") or group["parent_session_id"]
        sessions = list(groups.values())
        # Roll subagents up under the session that spawned them, so one task's
        # true cost is visible instead of being scattered across worker rows.
        parent_of = {s["session_id"]: s["parent_session_id"] for s in sessions}

        def root(sid: str) -> str:
            seen = set()
            while parent_of.get(sid) and sid not in seen:
                seen.add(sid)
                sid = parent_of[sid]
            return sid

        tasks: dict[str, dict] = {}
        for s in sessions:
            task = tasks.setdefault(root(s["session_id"]), {
                "task_session_id": root(s["session_id"]), "models": {},
                "sessions": 0, "worker_sessions": 0, "requests": 0, "errors": 0,
                "reported_prompt_tokens": 0, "cache_read_tokens": 0,
                "cache_creation_tokens": 0, "reported_completion_tokens": 0,
                "tool_continuations": 0,
            })
            task["sessions"] += 1
            task["worker_sessions"] += int(bool(s["parent_session_id"]))
            for field in ("requests", "errors", "reported_prompt_tokens",
                          "cache_read_tokens", "cache_creation_tokens",
                          "reported_completion_tokens", "tool_continuations"):
                task[field] += s[field]
            model = task["models"].setdefault(s["model"], {"requests": 0, "uncached_input": 0})
            model["requests"] += s["requests"]
            model["uncached_input"] += max(
                0, s["reported_prompt_tokens"] - s["cache_read_tokens"]
            )
        for task in tasks.values():
            # Cache reads are the cheap part; this is the number that grows cost.
            task["uncached_input_tokens"] = max(
                0, task["reported_prompt_tokens"] - task["cache_read_tokens"]
            )
            task["cache_hit_pct"] = round(
                100.0 * task["cache_read_tokens"] / task["reported_prompt_tokens"], 2
            ) if task["reported_prompt_tokens"] else None
        return {
            "since": since,
            "source": "provider_reported_usage",
            "note": "logical input includes cache reads; uncached_input_tokens drives cost",
            "tasks": sorted(tasks.values(), key=lambda t: -t["uncached_input_tokens"]),
            "sessions": sessions,
        }

    @app.get("/admin/catalog")
    async def admin_catalog(
        authorization: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ):
        await _require_admin(authorization, x_admin_token)
        return {
            "models": [
                {
                    "id": model.id,
                    "backend": model.backend,
                    "context": model.context,
                    "input_rate": model.input_rate,
                }
                for model in app.state.catalog.snapshot.models
                if not is_auto(model.id)
            ]
        }

    @app.get("/admin/keys")
    async def admin_list_keys(
        authorization: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ):
        await _require_admin(authorization, x_admin_token)
        keys = []
        for key in await list_keys(app.state.conn):
            item = key.public_dict()
            item["tokens_today"] = await daily_usage(app.state.conn, key.id)
            cap, used, reserved = await account_budget(
                app.state.conn, key.id, app.state.settings.default_daily_token_cap
            )
            item["account_tokens_today"] = used
            item["account_reserved_tokens"] = reserved
            item["account_daily_token_cap"] = cap
            keys.append(item)
        return {
            "keys": keys,
            "default_daily_token_cap": app.state.settings.default_daily_token_cap,
            "global_daily_token_cap": await get_global_daily_token_cap(
                app.state.conn, app.state.settings.global_daily_token_cap
            ),
            "global_tokens_today": await global_daily_usage(app.state.conn),
            "global_reserved_tokens": await global_daily_reserved(app.state.conn),
            "model_usage": await model_usage(app.state.conn),
        }

    @app.get("/admin/accounts")
    async def admin_list_accounts(
        authorization: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ):
        await _require_admin(authorization, x_admin_token)
        return {
            "accounts": await list_account_quotas(
                app.state.conn, app.state.settings.default_daily_token_cap
            )
        }

    @app.post("/admin/accounts/{auth_user_id}/cap")
    async def admin_update_account_cap(
        auth_user_id: int,
        request: Request,
        authorization: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ):
        await _require_admin(authorization, x_admin_token)
        body = await _read_json_body(request, 64 * 1024)
        try:
            cap = int(body.get("daily_token_cap"))
        except (TypeError, ValueError) as exc:
            raise RequestError("daily_token_cap must be an integer") from exc
        cap = await set_account_daily_token_cap(app.state.conn, auth_user_id, cap)
        return {"auth_user_id": auth_user_id, "daily_token_cap": cap}

    @app.post("/admin/accounts/{auth_user_id}/reset-usage")
    async def admin_reset_account_usage(
        auth_user_id: int,
        authorization: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ):
        await _require_admin(authorization, x_admin_token)
        if not await reset_account_daily_usage(app.state.conn, auth_user_id):
            raise HTTPException(404, "account not found")
        return {"reset": True, "auth_user_id": auth_user_id, "tokens_today": 0}

    @app.get("/admin/episodes")
    async def admin_episodes(
        authorization: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ):
        await _require_admin(authorization, x_admin_token)
        return await auto_episode_summary(app.state.conn)

    @app.get("/admin/auto-policy")
    async def admin_auto_policy(
        hours: float = 6.0,
        authorization: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ):
        await _require_admin(authorization, x_admin_token)
        report = await auto_policy_report(app.state.conn, hours=hours)
        report["stage"] = await app.state.router.auto_policy_stage()
        report["bandit"] = app.state.router.bandit.snapshot()
        report["turn0"] = app.state.router.turn0.meta if app.state.router.turn0 else None
        return report

    @app.post("/admin/auto-policy")
    async def admin_auto_policy_stage(
        body: dict,
        authorization: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ):
        """Switch B3/B4/B5 between `shadow` (record only) and `active`."""
        await _require_admin(authorization, x_admin_token)
        stage = str(body.get("stage") or "")
        if stage not in ("shadow", "active"):
            raise RequestError("stage must be shadow or active", status=400, code="invalid_request")
        await app.state.conn.execute(
            "INSERT INTO router_settings (key, value) VALUES ('auto_policy_v2', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (stage,),
        )
        await app.state.conn.commit()
        app.state.router._policy_stage = (stage, time.time())
        return {"stage": stage}

    @app.post("/admin/episodes/refresh")
    async def admin_refresh_episodes(
        authorization: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ):
        await _require_admin(authorization, x_admin_token)
        available = {model.id for model in app.state.catalog.snapshot.models if model.id != "auto"}
        return await refresh_auto_policy_preview(app.state.conn, available=available)

    @app.post("/admin/keys")
    async def admin_create_key(
        request: Request,
        x_admin_token: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ):
        await _require_admin(authorization, x_admin_token)
        body = await _read_json_body(request, 64 * 1024)
        label = str(body.get("label") or "issued")[:64]
        models = body.get("models")
        if models is not None:
            if not isinstance(models, list) or any(not isinstance(m, str) for m in models):
                raise RequestError("models must be a list of model ids")
            snapshot = app.state.catalog.snapshot
            known = {m.id for m in snapshot.models}
            models = [m for m in models if m in known]
        auth_user_id = body.get("auth_user_id")
        if auth_user_id is not None and not isinstance(auth_user_id, int):
            raise RequestError("auth_user_id must be an integer")
        is_admin = body.get("is_admin", False)
        if type(is_admin) is not bool:
            raise RequestError("is_admin must be a boolean")
        try:
            cap = int(body.get("daily_token_cap") or 0)
        except (TypeError, ValueError) as exc:
            raise RequestError("daily_token_cap must be an integer") from exc
        raw, key = await create_key(
            app.state.conn,
            label=label,
            auth_user_id=auth_user_id,
            is_admin=is_admin,
            daily_token_cap=max(0, cap),
            models=models,
        )
        return {"key": raw, "prefix": key.prefix, "id": key.id, "label": key.label}

    @app.post("/admin/global-cap")
    async def admin_update_global_cap(
        request: Request,
        authorization: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ):
        await _require_admin(authorization, x_admin_token)
        body = await _read_json_body(request, 64 * 1024)
        try:
            cap = int(body.get("daily_token_cap"))
        except (TypeError, ValueError) as exc:
            raise RequestError("daily_token_cap must be an integer") from exc
        cap = await set_global_daily_token_cap(app.state.conn, cap)
        return {
            "global_daily_token_cap": cap,
            "global_tokens_today": await global_daily_usage(app.state.conn),
        }

    @app.post("/admin/global-usage/reset")
    async def admin_reset_global_usage(
        authorization: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ):
        await _require_admin(authorization, x_admin_token)
        await reset_global_daily_usage(app.state.conn)
        return {"reset": True, "global_tokens_today": 0}

    @app.post("/admin/catalog/refresh")
    async def admin_catalog_refresh(
        authorization: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ):
        await _require_admin(authorization, x_admin_token)
        refreshed = await app.state.catalog.refresh()
        return {"refreshed": refreshed, "catalog": app.state.catalog.status()}

    @app.post("/admin/keys/{key_id}/account")
    async def admin_assign_key_account(
        key_id: int,
        request: Request,
        authorization: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ):
        await _require_admin(authorization, x_admin_token)
        body = await _read_json_body(request, 64 * 1024)
        try:
            auth_user_id = int(body.get("auth_user_id"))
        except (TypeError, ValueError) as exc:
            raise RequestError("auth_user_id must be an integer") from exc
        key = await assign_key_account(app.state.conn, key_id, auth_user_id)
        if key is None:
            raise HTTPException(404, "unknown key")
        return {"id": key.id, "auth_user_id": key.auth_user_id}

    @app.post("/admin/keys/{key_id}/revoke")
    async def admin_revoke_key(
        key_id: int,
        authorization: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ):
        await _require_admin(authorization, x_admin_token)
        if not await revoke(app.state.conn, str(key_id)):
            raise HTTPException(404, "key not found")
        return {"revoked": True, "id": key_id}

    @app.post("/admin/keys/{key_id}")
    async def admin_update_key(
        key_id: int,
        request: Request,
        authorization: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ):
        await _require_admin(authorization, x_admin_token)
        body = await _read_json_body(request, 64 * 1024)
        if "daily_token_cap" not in body:
            raise RequestError("daily_token_cap is required")
        try:
            cap = int(body.get("daily_token_cap"))
        except (TypeError, ValueError) as exc:
            raise RequestError("daily_token_cap must be an integer") from exc
        key = await set_daily_token_cap(app.state.conn, key_id, max(0, cap))
        if key is None:
            raise HTTPException(404, "key not found")
        item = key.public_dict()
        item["tokens_today"] = await daily_usage(app.state.conn, key.id)
        return item

    @app.post("/admin/keys/{key_id}/reset-usage")
    async def admin_reset_usage(
        key_id: int,
        authorization: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ):
        await _require_admin(authorization, x_admin_token)
        if not await reset_daily_usage(app.state.conn, key_id):
            raise HTTPException(404, "key not found")
        return {"reset": True, "id": key_id, "tokens_today": 0}

    @app.post("/admin/keys/{key_id}/rotate")
    async def admin_rotate_key(
        key_id: int,
        authorization: str | None = Header(default=None),
        x_admin_token: str | None = Header(default=None),
    ):
        await _require_admin(authorization, x_admin_token)
        rotated = await rotate_key(app.state.conn, key_id)
        if rotated is None:
            raise HTTPException(404, "key not found")
        raw, key = rotated
        return {"key": raw, "prefix": key.prefix, "id": key.id, "label": key.label}

    return app
