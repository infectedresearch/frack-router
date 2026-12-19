"""Subscription-plan headroom.

Two independent signals, because neither alone is trustworthy:

* **push** - every upstream response carries the provider's own view of the
  plan windows (``anthropic-ratelimit-unified-*``, ``x-codex-*``). Free, always
  fresh, but only observed while we are making requests.
* **pull** - the same endpoints the vendor CLIs use. Needed because the plan is
  also consumed outside this proxy, and because a window can reset while we are
  idle, which the push signal would never tell us about.

Percentages are normalised to 0-100 "used" and resets to unix seconds.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sqlite3
import time
from dataclasses import dataclass
from typing import Any

import httpx

from .oauth import OauthError, OauthStore

log = logging.getLogger("frack_router.quota")

# Mirrors Claude Code's own 60s de-dupe so we never storm a vendor endpoint.
PULL_CACHE_SECONDS = 60.0
# A credit refusal has no reset time. Keeping it forever stops Auto from the
# one request that would discover the balance came back (Grok Build does this).
REFUSAL_TTL_SECONDS = 30 * 60
# Providers restate the same window reset with sub-second jitter; only a move
# larger than this means the window actually rolled over.
_RESET_DRIFT_SECONDS = 120.0
_PULL_TIMEOUT = httpx.Timeout(10.0, connect=5.0)

# Anthropic header stem -> our window name. Their stems are abbreviations of
# the same windows the pull endpoint spells out.
_ANTHROPIC_HEADER_WINDOWS = {
    "5h": "five_hour",
    "7d": "seven_day",
    "7d_oi": "seven_day_overage_included",
}
# Windows the pull endpoint reports. `seven_day_overage_included` is the one
# that governs Fable, which is why Fable can be exhausted while Sonnet is fine.
_ANTHROPIC_PULL_WINDOWS = (
    "five_hour",
    "seven_day",
    "seven_day_opus",
    "seven_day_sonnet",
    "seven_day_overage_included",
    "seven_day_cowork",
    "seven_day_oauth_apps",
)
_WINDOW_LABELS = {
    "five_hour": "Current session (5h)",
    "seven_day": "Current week (all models)",
    "seven_day_opus": "Current week (Opus)",
    "seven_day_sonnet": "Current week (Sonnet)",
    "seven_day_overage_included": "Current week (Fable / overage)",
    "seven_day_cowork": "Current week (Cowork)",
    "seven_day_oauth_apps": "Current week (OAuth apps)",
    "primary": "Primary window",
    "billing_period": "Billing period",
    "weekly": "Weekly credits",
    "credits": "Credits",
    "tokens": "Token window",
    "requests": "Request window",
    "plan": "Plan status",
    "prepaid": "Prepaid API credits",
    "secondary": "Secondary window",
    "spend": "Usage credits",
}
# Which Anthropic window actually governs a given model, so the dashboard and
# the router can reason per-model instead of per-provider.
ANTHROPIC_MODEL_WINDOWS = (
    ("opus", "seven_day_opus"),
    ("fable", "seven_day_overage_included"),
    ("mythos", "seven_day_overage_included"),
    ("sonnet", "seven_day_sonnet"),
    ("haiku", "seven_day_sonnet"),
)


def window_label(provider: str, window: str) -> str:
    if provider == "antigravity" and window.startswith("model:"):
        return "Model quota (" + window.split(":", 1)[1].replace("gemini-", "Gemini ").replace("-", " ").title() + ")"
    if window.startswith("model:"):
        return f"Current week ({window.split(':', 1)[1].title()})"
    return _WINDOW_LABELS.get(window, window.replace("_", " "))


def anthropic_window_for_model(model_id: str) -> str:
    lowered = model_id.lower()
    for needle, window in ANTHROPIC_MODEL_WINDOWS:
        if needle in lowered:
            return window
    return "seven_day"


def _number(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out and out not in (float("inf"), float("-inf")) else None


@dataclass(frozen=True)
class QuotaObservation:
    provider: str
    window: str
    utilization: float | None  # percent used, 0-100
    resets_at: float | None  # unix seconds
    source: str
    detail: dict[str, Any] | None = None


def parse_response_headers(provider: str, headers: dict[str, str]) -> list[QuotaObservation]:
    """Extract plan headroom a provider volunteered on a normal response."""
    lower = {str(k).lower(): v for k, v in (headers or {}).items()}
    out: list[QuotaObservation] = []
    if provider == "anthropic":
        for stem, window in _ANTHROPIC_HEADER_WINDOWS.items():
            used = _number(lower.get(f"anthropic-ratelimit-unified-{stem}-utilization"))
            reset = _number(lower.get(f"anthropic-ratelimit-unified-{stem}-reset"))
            if used is None and reset is None:
                continue
            detail = {}
            threshold = lower.get(f"anthropic-ratelimit-unified-{stem}-surpassed-threshold")
            if threshold:
                detail["surpassed_threshold"] = threshold
            for key in ("status", "representative-claim", "fallback"):
                value = lower.get(f"anthropic-ratelimit-unified-{key}")
                if value:
                    detail[key.replace("-", "_")] = value
            out.append(QuotaObservation(
                provider="anthropic", window=window,
                # Headers are a 0-1 fraction; the pull endpoint is 0-100.
                utilization=None if used is None else used * 100.0,
                resets_at=reset, source="headers", detail=detail or None,
            ))
    elif provider == "openai":
        for stem, window in (("primary", "primary"), ("secondary", "secondary")):
            used = _number(lower.get(f"x-codex-{stem}-used-percent"))
            reset = _number(lower.get(f"x-codex-{stem}-reset-at"))
            if used is None and reset is None:
                continue
            detail = {}
            minutes = _number(lower.get(f"x-codex-{stem}-window-minutes"))
            if minutes is not None:
                detail["window_minutes"] = minutes
            for key in ("limit-name", "rate-limit-reached-type", "credits-balance"):
                value = lower.get(f"x-codex-{key}")
                if value:
                    detail[key.replace("-", "_")] = value
            out.append(QuotaObservation(
                provider="openai", window=window, utilization=used,
                resets_at=reset, source="headers", detail=detail or None,
            ))
    elif provider == "xai":
        for kind, window in (("tokens", "tokens"), ("requests", "requests")):
            limit = _number(lower.get(f"x-ratelimit-limit-{kind}"))
            remaining = _number(lower.get(f"x-ratelimit-remaining-{kind}"))
            if not limit or remaining is None:
                continue
            used = max(0.0, min(100.0, (limit - remaining) / limit * 100.0))
            out.append(QuotaObservation(
                provider="xai", window=window, utilization=used,
                resets_at=None, source="headers",
                detail={"limit": limit, "remaining": remaining},
            ))
    return out


def _anthropic_pull(payload: dict[str, Any]) -> list[QuotaObservation]:
    out: list[QuotaObservation] = []
    for window in _ANTHROPIC_PULL_WINDOWS:
        entry = payload.get(window)
        if not isinstance(entry, dict):
            continue
        resets = entry.get("resets_at")
        out.append(QuotaObservation(
            provider="anthropic", window=window,
            utilization=_number(entry.get("utilization")),
            resets_at=_iso_to_epoch(resets), source="endpoint",
        ))
    extra = payload.get("extra_usage")
    if isinstance(extra, dict) and extra.get("is_enabled"):
        out.append(QuotaObservation(
            provider="anthropic", window="spend",
            utilization=_number(extra.get("utilization")),
            resets_at=None, source="endpoint",
            detail={k: extra.get(k) for k in ("monthly_limit", "used_credits", "currency")},
        ))
    for limit in payload.get("limits") or []:
        if not isinstance(limit, dict) or not limit.get("is_active"):
            continue
        scope = (limit.get("scope") or {}).get("model") or {}
        display = scope.get("display_name")
        # Name model-scoped limits after the model so routing can match them:
        # this is how "Fable is spent but Sonnet is fine" becomes actionable.
        window = f"model:{display.lower()}" if display else str(limit.get("kind") or "limit")
        out.append(QuotaObservation(
            provider="anthropic", window=window,
            utilization=_number(limit.get("percent")),
            resets_at=_iso_to_epoch(limit.get("resets_at")), source="endpoint",
            detail={"group": limit.get("group"), "severity": limit.get("severity"),
                    "model": display},
        ))
    return out


def _xai_pull(payload: dict[str, Any]) -> list[QuotaObservation]:
    """xAI's credit pool is the quota grok.com shows; the dollar ledger is not.

    `GET /v1/billing?format=credits` returns `creditUsagePercent` for the
    current period. A dollar `monthlyLimit` of 0 is not that pool, so a
    percentage from it would be a lie.
    """
    config = payload.get("config") if isinstance(payload.get("config"), dict) else payload
    if not isinstance(config, dict):
        return []
    out: list[QuotaObservation] = []
    percent = _number(config.get("creditUsagePercent"))
    period = config.get("currentPeriod") if isinstance(config.get("currentPeriod"), dict) else {}
    period_end = period.get("end") or config.get("billingPeriodEnd")
    if percent is not None:
        kind = str(period.get("type") or "")
        products = [
            {"product": item.get("product"), "used_percent": _number(item.get("usagePercent"))}
            for item in config.get("productUsage") or []
            if isinstance(item, dict) and item.get("product")
        ]
        out.append(QuotaObservation(
            provider="xai", window="weekly" if "WEEKLY" in kind else "credits",
            utilization=min(100.0, max(0.0, percent)),
            resets_at=_iso_to_epoch(period_end), source="endpoint",
            detail={"period": kind or None, "products": products or None},
        ))
    used = _number((config.get("used") or {}).get("val"))
    limit = _number((config.get("monthlyLimit") or {}).get("val"))
    on_demand = _number((config.get("onDemandCap") or {}).get("val"))
    if used is None and limit is None and on_demand is None:
        return out
    utilization = None
    if limit and limit > 0 and used is not None:
        utilization = min(100.0, used / limit * 100.0)
    out.append(QuotaObservation(
        provider="xai", window="billing_period",
        utilization=utilization,
        resets_at=_iso_to_epoch(config.get("billingPeriodEnd")),
        source="endpoint",
        detail={"used": used, "monthly_limit": limit, "on_demand_cap": on_demand,
                "period_start": config.get("billingPeriodStart"),
                "no_allowance_configured": not limit and not on_demand},
    ))
    return out


def _openai_pull(payload: dict[str, Any]) -> list[QuotaObservation]:
    out: list[QuotaObservation] = []
    rate = payload.get("rate_limit") or {}
    for key, window in (("primary_window", "primary"), ("secondary_window", "secondary")):
        entry = rate.get(key)
        if not isinstance(entry, dict):
            continue
        out.append(QuotaObservation(
            provider="openai", window=window,
            utilization=_number(entry.get("used_percent")),
            resets_at=_number(entry.get("reset_at")), source="endpoint",
            detail={"window_seconds": entry.get("limit_window_seconds"),
                    "plan_type": payload.get("plan_type")},
        ))
    spend = (payload.get("spend_control") or {}).get("individual_limit")
    if isinstance(spend, dict):
        out.append(QuotaObservation(
            provider="openai", window="spend",
            utilization=_number(spend.get("used_percent")),
            resets_at=_number(spend.get("reset_at")), source="endpoint",
            detail={k: spend.get(k) for k in ("limit", "used", "remaining")},
        ))
    return out


TICKS_PER_USD = 10_000_000_000


def usd_from_usage(usage: dict[str, Any] | None) -> float | None:
    """xAI reports request cost in ticks (10_000_000_000 = $1) or nano-USD."""
    if not isinstance(usage, dict):
        return None
    ticks = _number(usage.get("cost_in_usd_ticks"))
    if ticks is not None:
        return max(0.0, ticks / TICKS_PER_USD)
    nano = _number(usage.get("cost_in_nano_usd"))
    if nano is not None:
        return max(0.0, nano / 1_000_000_000)
    return None


def _refusal_expired(source: str | None, observed_at: float | None, now: float) -> bool:
    if source != "refusal" or observed_at is None:
        return False
    return now - float(observed_at) >= REFUSAL_TTL_SECONDS


def _iso_to_epoch(value: Any) -> float | None:
    if value in (None, ""):
        return None
    number = _number(value)
    if number is not None:
        return number
    from datetime import datetime

    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _google_model(model_id: str) -> str:
    return re.sub(r"-(low|medium|high|tiered)$", "", model_id)


def _google_pull(payload: dict[str, Any]) -> list[QuotaObservation]:
    models = payload.get("models")
    if not isinstance(models, dict):
        raise ValueError("Google quota response has no models")
    grouped = {}
    for model_id, model in models.items():
        if not model_id.startswith("gemini-") or not isinstance(model, dict):
            continue
        info = model.get("quotaInfo") or {}
        raw = info.get("remainingFraction")
        # Google serializes protobuf JSON, which omits a zero float: an exhausted
        # model arrives as {"resetTime": ...} alone. Skipping it left the last
        # healthy reading on the dashboard while every request 429'd.
        fraction = 0.0 if raw is None and info.get("resetTime") else _number(raw)
        if isinstance(raw, bool) or fraction is None or not 0 <= fraction <= 1:
            continue
        canonical = _google_model(model_id)
        used = round((1 - fraction) * 100, 4)
        reset = _iso_to_epoch(info.get("resetTime"))
        observation = QuotaObservation("antigravity", "model:" + canonical, used, reset, "google-account",
                                       {"label": "Model quota", "model": canonical})
        # Effort variants share a quota. Report once, conservatively if a
        # provider snapshot contains differing readings; never add them up.
        prior = grouped.get(canonical)
        if prior is None or used > prior.utilization:
            grouped[canonical] = observation
    if not grouped:
        raise ValueError("Google returned no usable quota readings")
    return list(grouped.values())


_GOOGLE_RESET = re.compile(r"quota reached.*?resets in\s*((?:\d+h)?(?:\d+m)?(?:\d+(?:\.\d+)?s)?)", re.I | re.S)


def google_refusal_observation(upstream_model: str, reason: str | None, now: float | None = None) -> QuotaObservation | None:
    match = _GOOGLE_RESET.search(reason or "")
    if not match or not match[1] or not upstream_model.startswith("gemini-"):
        return None
    parts = dict((unit, float(value)) for value, unit in re.findall(r"(\d+(?:\.\d+)?)([hms])", match[1]))
    seconds = parts.get("h", 0) * 3600 + parts.get("m", 0) * 60 + parts.get("s", 0)
    if seconds <= 0:
        return None
    canonical = _google_model(upstream_model)
    return QuotaObservation("antigravity", "model:" + canonical, 100.0, (now or time.time()) + seconds,
                            "refusal-reset", {"label": "Model quota", "model": canonical,
                                              "reason": (reason or "")[:300]})


class QuotaTracker:
    """Owns plan-headroom state: observes pushes, pulls lazily, persists both."""

    def __init__(
        self,
        conn,
        client: httpx.AsyncClient,
        oauth: OauthStore | None,
        budgets: dict[str, float] | None = None,
        google_backend=None,
    ):
        self.conn = conn
        self.client = client
        self.oauth = oauth
        self.google_backend = google_backend
        self.budgets = {k: float(v) for k, v in (budgets or {}).items() if v and float(v) > 0}
        self._last_pull: dict[str, float] = {}
        self._last_error: dict[str, str] = {}

    async def record(self, observations: list[QuotaObservation], rid: str | None = None) -> None:
        if not observations:
            return
        now = time.time()
        rows = [
            (now, o.provider, o.window, o.utilization, o.resets_at, o.source, rid,
             json.dumps(o.detail, separators=(",", ":")) if o.detail else None)
            for o in observations
        ]
        last: Exception | None = None
        for attempt in range(5):
            try:
                await self.conn.executemany(
                    "INSERT INTO quota_snapshots "
                    "(observed_at,provider,window,utilization,resets_at,source,rid,detail_json) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    rows,
                )
                await self.conn.commit()
                return
            except sqlite3.OperationalError as exc:
                last = exc
                try:
                    await self.conn.rollback()
                except Exception:
                    pass
                if "locked" not in str(exc).lower() or attempt == 4:
                    raise
                await asyncio.sleep(0.25 * (attempt + 1))
        if last:
            raise last

    async def note_available(self, provider: str, rid: str | None = None) -> None:
        """A later success supersedes a credit refusal.

        The latest row for the `plan` window wins. A null utilization is not
        exhaustion, so routing stops treating the provider as spent without
        inventing a healthy percentage the billing endpoint did not report.
        """
        try:
            await self.record([QuotaObservation(
                provider=provider, window="plan", utilization=None, resets_at=None,
                source="success", detail={"cleared": True},
            )], rid)
        except Exception:
            log.exception("failed to clear quota block for %s", provider)

    async def reconcile_refusal(self, provider: str, backend: str) -> None:
        """Drop a refusal that a later successful request already disproved."""
        cursor = await self.conn.execute(
            "SELECT observed_at,utilization FROM quota_snapshots "
            "WHERE provider=? AND window='plan' ORDER BY id DESC LIMIT 1",
            (provider,),
        )
        row = await cursor.fetchone()
        if not row or row["utilization"] is None or row["utilization"] < 98:
            return
        cursor = await self.conn.execute(
            "SELECT 1 FROM rollouts WHERE backend=? AND status>0 AND status<400 "
            "AND timestamp>? LIMIT 1",
            (backend, row["observed_at"]),
        )
        if await cursor.fetchone():
            await self.note_available(provider)

    async def ensure_prepaid_baselines(self) -> None:
        """Show a $0-spent prepaid row before the first API request."""
        for provider in self.budgets:
            cursor = await self.conn.execute(
                "SELECT 1 FROM quota_snapshots WHERE provider=? AND window='prepaid' LIMIT 1",
                (provider,),
            )
            if await cursor.fetchone():
                continue
            await self._write_prepaid(provider, exhausted=False)

    async def note_spend(self, provider: str, usd: float, rid: str | None = None) -> None:
        """Add one request's USD to a prepaid budget and refresh its used %.

        A rid that was already recorded is a no-op, so a persist retry or a
        backfill cannot double-count a streamed completion.
        """
        if provider not in self.budgets or usd <= 0:
            return
        try:
            await self.conn.execute("BEGIN IMMEDIATE")
            if rid:
                cursor = await self.conn.execute(
                    "SELECT 1 FROM provider_spend WHERE provider=? AND rid=? LIMIT 1",
                    (provider, rid),
                )
                if await cursor.fetchone():
                    await self.conn.commit()
                    return
            await self.conn.execute(
                "INSERT INTO provider_spend (observed_at,provider,usd,rid) VALUES (?,?,?,?)",
                (time.time(), provider, usd, rid),
            )
            await self.conn.commit()
            await self._write_prepaid(provider, exhausted=False, rid=rid)
        except sqlite3.IntegrityError:
            try:
                await self.conn.rollback()
            except Exception:
                pass
        except Exception:
            try:
                await self.conn.rollback()
            except Exception:
                pass
            log.exception("failed to record prepaid spend for %s", provider)

    async def backfill_prepaid(self, backend: str, provider: str) -> dict[str, float]:
        """Insert missing prepaid spend from stored rollout usage, then refresh."""
        if provider not in self.budgets:
            return {"inserted": 0, "skipped": 0, "spent_usd": 0.0}
        cursor = await self.conn.execute(
            "SELECT rid, usage_json FROM rollouts "
            "WHERE backend=? AND status>0 AND status<400",
            (backend,),
        )
        rows = await cursor.fetchall()
        inserted = skipped = 0
        await self.conn.execute("BEGIN IMMEDIATE")
        try:
            for row in rows:
                try:
                    usage = json.loads(row["usage_json"] or "{}")
                except (TypeError, json.JSONDecodeError):
                    usage = None
                usd = usd_from_usage(usage if isinstance(usage, dict) else None)
                rid = row["rid"]
                if not usd or not rid:
                    skipped += 1
                    continue
                exists = await self.conn.execute(
                    "SELECT 1 FROM provider_spend WHERE provider=? AND rid=? LIMIT 1",
                    (provider, rid),
                )
                if await exists.fetchone():
                    skipped += 1
                    continue
                await self.conn.execute(
                    "INSERT INTO provider_spend (observed_at,provider,usd,rid) VALUES (?,?,?,?)",
                    (time.time(), provider, usd, rid),
                )
                inserted += 1
            await self.conn.commit()
        except Exception:
            await self.conn.rollback()
            raise
        await self._write_prepaid(provider, exhausted=False)
        return {
            "inserted": inserted,
            "skipped": skipped,
            "spent_usd": await self._spent(provider),
        }

    async def _spent(self, provider: str) -> float:
        cursor = await self.conn.execute(
            "SELECT COALESCE(SUM(usd), 0) FROM provider_spend WHERE provider=?",
            (provider,),
        )
        row = await cursor.fetchone()
        return float(row[0] or 0)

    async def _write_prepaid(
        self, provider: str, *, exhausted: bool, rid: str | None = None,
    ) -> None:
        budget = self.budgets[provider]
        spent = await self._spent(provider)
        utilization = 100.0 if exhausted else min(100.0, spent / budget * 100.0)
        remaining = 0.0 if exhausted or utilization >= 100 else max(0.0, budget - spent)
        await self.record([QuotaObservation(
            provider=provider, window="prepaid", utilization=utilization, resets_at=None,
            source="exhausted" if exhausted else "spend",
            detail={
                "spent_usd": round(spent, 6),
                "budget_usd": budget,
                "remaining_usd": round(remaining, 6),
                "hard_exhausted": exhausted,
            },
        )], rid)

    async def observe_block(self, provider: str, reason: str, rid: str | None = None) -> None:
        """A provider refusing for credit reasons is itself a quota reading.

        Providers without a usage endpoint only tell us they are spent by
        refusing, so record that as 100% rather than showing 'unknown'.
        """
        try:
            await self.record([QuotaObservation(
                provider=provider, window="plan", utilization=100.0, resets_at=None,
                source="refusal", detail={"reason": reason[:300]},
            )], rid)
            if provider in self.budgets:
                await self._write_prepaid(provider, exhausted=True, rid=rid)
        except Exception:
            log.exception("failed to record quota block for %s", provider)

    async def observe_google_refusal(self, upstream_model: str, reason: str | None, rid: str | None = None) -> bool:
        """Google's refusal names the reset; record the model as spent until then.

        The quota pull only runs when the dashboard is viewed, so without this a
        spent model kept looking healthy to Auto until someone opened the page.
        """
        observation = google_refusal_observation(upstream_model, reason)
        if observation is None:
            return False
        try:
            await self.record([observation], rid)
        except Exception:
            log.exception("failed to record Google quota refusal for %s", upstream_model)
            return False
        return True

    async def observe_headers(self, provider: str, headers: dict[str, str], rid: str) -> None:
        try:
            await self.record(parse_response_headers(provider, headers), rid)
        except Exception:  # telemetry must never break a completion
            log.exception("failed to record quota headers for %s", provider)

    async def refresh(self, provider: str, *, force: bool = False) -> bool:
        """Pull authoritative numbers. Cached, so a page refresh cannot storm."""
        if provider == "antigravity":
            if self.google_backend is None:
                return False
            now = time.time()
            if not force and now - self._last_pull.get(provider, 0) < PULL_CACHE_SECONDS:
                return False
            self._last_pull[provider] = now
            try:
                from .google_catalog import fetch_payload
                payload = await asyncio.wait_for(fetch_payload(self.client, self.google_backend), 15)
                await self.record(_google_pull(payload))
            except (httpx.HTTPError, ValueError, OSError, RuntimeError, TimeoutError) as exc:
                self._last_error[provider] = "Google quota refresh failed: " + type(exc).__name__
                return False
            self._last_error.pop(provider, None)
            return True
        if provider not in ("anthropic", "openai", "xai") or not self.oauth:
            return False
        now = time.time()
        if not force and now - self._last_pull.get(provider, 0) < PULL_CACHE_SECONDS:
            return False
        self._last_pull[provider] = now
        try:
            token = await self.oauth.access_token(provider)
            if provider == "anthropic":
                response = await self.client.get(
                    "https://api.anthropic.com/v1/usage",
                    headers={"Authorization": f"Bearer {token.access}",
                             "anthropic-version": "2023-06-01",
                             "Content-Type": "application/json"},
                    timeout=_PULL_TIMEOUT,
                )
            elif provider == "xai":
                response = await self.client.get(
                    "https://api.x.ai/v1/billing?format=credits",
                    headers={"Authorization": f"Bearer {token.access}",
                             "x-client": "frack-router"},
                    timeout=_PULL_TIMEOUT,
                )
            else:
                headers = {"Authorization": f"Bearer {token.access}"}
                for key, value in token.extra_headers:
                    headers[key] = value
                response = await self.client.get(
                    "https://api.openai.com/v1/usage",
                    headers=headers, timeout=_PULL_TIMEOUT,
                )
            if response.status_code >= 400:
                self._last_error[provider] = f"usage endpoint returned {response.status_code}"
                return False
            payload = response.json()
            if not isinstance(payload, dict):
                self._last_error[provider] = "usage endpoint returned a non-object"
                return False
        except (OauthError, httpx.HTTPError, ValueError) as exc:
            self._last_error[provider] = f"{type(exc).__name__}: {exc}"[:200]
            return False
        observations = {
            "anthropic": _anthropic_pull,
            "openai": _openai_pull,
            "xai": _xai_pull,
        }[provider](payload)
        await self.record(observations)
        self._last_error.pop(provider, None)
        return bool(observations)

    async def snapshot(self, providers: tuple[str, ...] = ("anthropic", "openai", "xai", "xai_api", "antigravity")) -> dict[str, Any]:
        """Latest value per window, preferring whichever signal is newer."""
        cursor = await self.conn.execute(
            "SELECT provider,window,utilization,resets_at,source,observed_at,detail_json "
            "FROM quota_snapshots WHERE id IN "
            "(SELECT MAX(id) FROM quota_snapshots GROUP BY provider,window)"
            " ORDER BY provider,window"
        )
        now = time.time()
        out: dict[str, list[dict[str, Any]]] = {}
        async for row in cursor:
            resets_at = row["resets_at"]
            # A window past its reset is stale: report it as unknown rather than
            # showing yesterday's exhaustion as if it were current.
            expired = bool(resets_at and resets_at <= now) or _refusal_expired(
                row["source"], row["observed_at"], now
            )
            used = None if expired else row["utilization"]
            detail = json.loads(row["detail_json"]) if row["detail_json"] else None
            out.setdefault(row["provider"], []).append({
                "window": row["window"],
                "label": window_label(row["provider"], row["window"]),
                "used_percent": used,
                "remaining_percent": None if used is None else max(0.0, round(100.0 - used, 2)),
                "resets_at": resets_at,
                "resets_in_s": None if not resets_at else max(0, int(resets_at - now)),
                "source": row["source"],
                "observed_at": row["observed_at"],
                "age_s": int(now - row["observed_at"]),
                "stale": expired,
                "detail": detail,
            })
        return {
            "providers": {p: out.get(p, []) for p in providers},
            "errors": dict(self._last_error),
        }

    async def utilization_for(self, models: dict[str, str]) -> dict[str, float]:
        """model id -> percent used of the window that governs it.

        Only models whose plan we can actually observe appear here; an unknown
        model is treated as having headroom rather than being penalised.
        """
        cursor = await self.conn.execute(
            "SELECT provider,window,utilization,resets_at,observed_at,source FROM quota_snapshots "
            "WHERE id IN (SELECT MAX(id) FROM quota_snapshots GROUP BY provider,window)"
        )
        now = time.time()
        # (utilization, observed_at). A null utilization is not a reading.
        latest: dict[tuple[str, str], tuple[float, float]] = {}
        async for row in cursor:
            if row["utilization"] is None:
                continue
            if row["resets_at"] and row["resets_at"] <= now:
                continue  # window already rolled over
            if _refusal_expired(row["source"], row["observed_at"], now):
                continue  # balance may have returned; let the next request check
            latest[(row["provider"], row["window"])] = (
                float(row["utilization"]), float(row["observed_at"] or 0)
            )
        out: dict[str, float] = {}
        for model_id, provider in models.items():
            if provider in self.budgets:
                prepaid = latest.get((provider, "prepaid"))
                plan = latest.get((provider, "plan"))
                if prepaid and plan:
                    out[model_id] = (plan if plan[1] > prepaid[1] else prepaid)[0]
                elif prepaid:
                    out[model_id] = prepaid[0]
                elif plan:
                    out[model_id] = plan[0]
                continue
            if provider == "xai":
                # The credits pull is the weekly pool grok.com shows. A dollar
                # ledger with no cap is utilization=None and is skipped above.
                # A newer credit refusal still wins until the next pull.
                readings = [
                    latest[(provider, window)]
                    for window in ("weekly", "credits", "billing_period", "plan")
                    if (provider, window) in latest
                ]
                if readings:
                    out[model_id] = max(readings, key=lambda item: item[1])[0]
                rate = [
                    latest[(provider, window)][0]
                    for window in ("tokens", "requests")
                    if (provider, window) in latest
                ]
                if rate:
                    current = out.get(model_id)
                    out[model_id] = max(rate) if current is None else max(current, *rate)
                continue
            if provider == "openai":
                windows = ("primary", "secondary")
            elif provider == "anthropic":
                windows = ("five_hour", "seven_day", anthropic_window_for_model(model_id))
            elif provider == "antigravity":
                windows = ("model:" + _google_model(model_id),)
            else:
                continue
            values = [latest[(provider, w)][0] for w in windows if (provider, w) in latest]
            # Model-scoped limits (e.g. a per-model weekly cap) only bind the
            # model they name, so match them by name rather than by window.
            lowered = model_id.lower()
            values += [
                used for (prov, window), (used, _) in latest.items()
                if prov == provider and window.startswith("model:")
                and window.split(":", 1)[1] in lowered
            ]
            if values:
                out[model_id] = max(values)
        return out

    async def expiry_bonus_for(self, models: dict[str, str]) -> dict[str, float]:
        """model id -> use-it-or-lose-it urgency score for expiring-soon quota.

        Returns a positive score (`remaining_pct / hours_left`) only when a
        provider has high unused capacity in a window resetting soon (<=4h for
        short windows with >=50% left, or <=48h for multi-day windows with >=40%
        left). Used purely as a cold-start tie-breaker in Auto routing.
        """
        cursor = await self.conn.execute(
            "SELECT provider,window,utilization,resets_at,observed_at,source FROM quota_snapshots "
            "WHERE id IN (SELECT MAX(id) FROM quota_snapshots GROUP BY provider,window)"
        )
        now = time.time()
        provider_bonus: dict[str, float] = {}
        async for row in cursor:
            used = row["utilization"]
            resets_at = row["resets_at"]
            if used is None or not resets_at or resets_at <= now:
                continue
            if _refusal_expired(row["source"], row["observed_at"], now):
                continue
            remaining = max(0.0, 100.0 - float(used))
            resets_in_s = resets_at - now
            win = str(row["window"] or "").lower()
            is_short = win in ("five_hour", "session") or win.startswith("model:")
            qualifies = (
                (is_short and remaining >= 50.0 and resets_in_s <= 4 * 3600)
                or (not is_short and remaining >= 40.0 and resets_in_s <= 48 * 3600)
            )
            if not qualifies:
                continue
            score = round(remaining / max(resets_in_s / 3600.0, 0.25), 2)
            prov = str(row["provider"])
            if score > provider_bonus.get(prov, 0.0):
                provider_bonus[prov] = score

        return {
            mid: provider_bonus[prov]
            for mid, prov in models.items()
            if prov in provider_bonus
        }

    async def burn_analysis(self, provider: str, window: str, hours: int = 168) -> dict[str, Any]:
        """Empirically price a plan window in tokens.

        Between two consecutive observations of the same window we know exactly
        how much utilization moved and which requests happened in between. That
        turns "is Opus really 1.67x Sonnet on my plan?" into a measurement
        instead of an inference from list prices.
        """
        since = time.time() - max(1, hours) * 3600
        cursor = await self.conn.execute(
            "SELECT observed_at,utilization,resets_at FROM quota_snapshots "
            "WHERE provider=? AND window=? AND utilization IS NOT NULL AND observed_at>=? "
            "ORDER BY observed_at",
            (provider, window, since),
        )
        points = [dict(row) for row in await cursor.fetchall()]
        intervals: list[dict[str, Any]] = []
        for previous, current in zip(points, points[1:]):
            delta = current["utilization"] - previous["utilization"]
            # A drop means the window rolled over; so does the reset moving to a
            # new time. Providers report the reset with sub-second jitter, so
            # compare with tolerance or every pair looks like a rollover.
            rolled = (
                previous["resets_at"] and current["resets_at"]
                and abs(current["resets_at"] - previous["resets_at"]) > _RESET_DRIFT_SECONDS
            )
            if delta <= 0 or rolled:
                continue
            intervals.append({"start": previous["observed_at"],
                              "end": current["observed_at"], "delta": delta})
        totals: dict[str, dict[str, float]] = {}
        attributed = unattributed = 0.0
        for interval in intervals:
            cursor = await self.conn.execute(
                "SELECT model,backend,prompt_tokens,completion_tokens,cached_tokens,usage_json "
                "FROM rollouts WHERE timestamp>? AND timestamp<=? AND status<400",
                (interval["start"], interval["end"]),
            )
            rows = [dict(r) for r in await cursor.fetchall()]
            mine = [r for r in rows if self._provider_of(r["backend"]) == provider]
            if not mine:
                # Utilization moved with no request of ours: the plan is being
                # spent elsewhere. Worth surfacing, not silently averaging away.
                unattributed += interval["delta"]
                continue
            attributed += interval["delta"]
            weight = interval["delta"] / len(mine)
            for row in mine:
                usage = json.loads(row["usage_json"] or "null") or {}
                details = usage.get("prompt_tokens_details") or {}
                cached = float(row["cached_tokens"] or details.get("cached_tokens") or 0)
                prompt = float(row["prompt_tokens"] or 0)
                entry = totals.setdefault(row["model"], {
                    "requests": 0.0, "plan_percent": 0.0, "uncached_input": 0.0,
                    "cache_read": 0.0, "cache_write": 0.0, "output": 0.0,
                })
                entry["requests"] += 1
                entry["plan_percent"] += weight
                entry["cache_read"] += cached
                entry["cache_write"] += float(details.get("cache_creation_tokens") or 0)
                entry["uncached_input"] += max(0.0, prompt - cached
                                               - float(details.get("cache_creation_tokens") or 0))
                entry["output"] += float(row["completion_tokens"] or 0)
        for entry in totals.values():
            billable = entry["uncached_input"] + entry["cache_write"] + entry["output"]
            entry["plan_percent_per_mtok_billable"] = (
                round(entry["plan_percent"] / billable * 1_000_000, 4) if billable else None
            )
            entry["plan_percent"] = round(entry["plan_percent"], 4)
        return {
            "provider": provider, "window": window, "hours": hours,
            "observations": len(points), "usable_intervals": len(intervals),
            "attributed_percent": round(attributed, 3),
            "unattributed_percent": round(unattributed, 3),
            "note": "plan_percent is split evenly across requests in an interval; "
                    "precision improves as observation density rises",
            "models": dict(sorted(totals.items(), key=lambda kv: -kv[1]["plan_percent"])),
        }

    def _provider_of(self, backend: str) -> str:
        spec = getattr(self, "_backend_providers", {}).get(backend)
        if spec:
            return spec
        return {"openai": "openai", "anthropic": "anthropic", "xai": "xai"}.get(backend, backend)

    async def worst_utilization(self, provider: str, model_id: str) -> float | None:
        """Highest used-percent among the windows that govern this model."""
        windows = {"primary", "secondary"} if provider == "openai" else {
            "five_hour", "seven_day", anthropic_window_for_model(model_id)
        }
        if provider == "antigravity":
            windows = {"model:" + _google_model(model_id)}
        cursor = await self.conn.execute(
            "SELECT window,utilization,resets_at FROM quota_snapshots WHERE id IN "
            "(SELECT MAX(id) FROM quota_snapshots WHERE provider=? GROUP BY window)",
            (provider,),
        )
        now = time.time()
        worst: float | None = None
        async for row in cursor:
            if row["window"] not in windows or row["utilization"] is None:
                continue
            if row["resets_at"] and row["resets_at"] <= now:
                continue
            worst = row["utilization"] if worst is None else max(worst, row["utilization"])
        return worst
