"""Admin efficiency numbers from stored captures. No provider calls."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any

from .replay import RATES, cost_of, Row

_OPUS = "claude-opus-5"
_SONNET = "claude-sonnet-5"


def _split(row: dict[str, Any]) -> tuple[int, int, int, int, int]:
    usage = json.loads(row.get("usage_json") or "null") or {}
    details = usage.get("prompt_tokens_details") or {}
    prompt = int(row.get("prompt_tokens") or 0)
    cached = int(row.get("cached_tokens") or details.get("cached_tokens") or 0)
    write = int(details.get("cache_creation_tokens") or 0)
    uncached = max(0, prompt - cached - write)
    output = int(row.get("completion_tokens") or 0)
    return uncached, cached, write, output, prompt


def _price(model: str, uncached: int, cached: int, write: int, output: int) -> float:
    if model not in RATES:
        return 0.0
    return cost_of(model, Row(
        model=model, uncached=uncached, cache_read=cached, cache_write=write,
        output=output, prompt_tokens=uncached + cached + write,
        session_id="-", messages=[],
    ))


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    routed = opus = sonnet = nocache = tax = 0.0
    prompt = cached = uncached = write = output = errors = switches = 0
    prev: str | None = None
    reasons: dict[str, int] = {}
    models: dict[str, int] = {}
    tiers: dict[str, int] = {}
    for row in rows:
        unc, cr, cw, out, inp = _split(row)
        model = str(row.get("model") or "")
        prompt += inp
        cached += cr
        write += cw
        uncached += unc
        output += out
        status = int(row.get("status") or 0)
        if status >= 400:
            errors += 1
        if prev and model and prev != model:
            switches += 1
        if model:
            prev = model
            models[model] = models.get(model, 0) + 1
        reason = str(row.get("route_reason") or "-").split("_cache")[0]
        reasons[reason] = reasons.get(reason, 0) + 1
        tier = str(row.get("route_tier") or "-")
        tiers[tier] = tiers.get(tier, 0) + 1
        paid = _price(model, unc, cr, cw, out)
        routed += paid
        opus += _price(_OPUS, unc, cr, cw, out)
        sonnet += _price(_SONNET, unc, cr, cw, out)
        nocache += _price(model, inp, 0, 0, out)
        tax += paid - _price(model, 0, cr + cw + unc, 0, out)
    hit = 100.0 * cached / prompt if prompt else 0.0
    return {
        "requests": len(rows),
        "errors": errors,
        "switches": switches,
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "cache_write_tokens": write,
        "uncached_tokens": uncached,
        "output_tokens": output,
        "cache_hit_pct": round(hit, 1),
        "as_routed_usd": round(routed, 2),
        "all_opus_usd": round(opus, 2),
        "all_sonnet_usd": round(sonnet, 2),
        "no_cache_usd": round(nocache, 2),
        "saved_vs_opus_pct": round(100.0 * (opus - routed) / opus, 1) if opus else None,
        "cache_saved_pct": round(100.0 * (nocache - routed) / nocache, 1) if nocache else None,
        "switch_tax_usd": round(tax, 2),
        "models": dict(sorted(models.items(), key=lambda kv: -kv[1])),
        "reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
        "tiers": dict(sorted(tiers.items(), key=lambda kv: -kv[1])),
    }


def series(rows: list[dict[str, Any]], *, hours: int, now: float) -> list[dict[str, Any]]:
    """One point per UTC day in the window, oldest first. Empty days stay in."""
    days = max(1, (max(1, hours) + 23) // 24)
    end = datetime.fromtimestamp(now, timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    start = end.timestamp() - (days - 1) * 86400
    buckets: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for offset in range(days):
        stamp = start + offset * 86400
        label = datetime.fromtimestamp(stamp, timezone.utc).strftime("%m-%d")
        order.append(label)
        buckets[label] = []
    for row in rows:
        ts = float(row.get("timestamp") or 0)
        if ts < start:
            continue
        label = datetime.fromtimestamp(ts, timezone.utc).strftime("%m-%d")
        if label in buckets:
            buckets[label].append(row)
    points = []
    for label in order:
        summary = summarize(buckets[label])
        points.append({
            "day": label,
            "requests": summary["requests"],
            "cache_hit_pct": summary["cache_hit_pct"],
            "as_routed_usd": summary["as_routed_usd"],
            "all_opus_usd": summary["all_opus_usd"],
            "saved_vs_opus_pct": summary["saved_vs_opus_pct"],
        })
    return points


async def report(conn, *, hours: int = 24) -> dict[str, Any]:
    now = time.time()
    since = now - max(1, hours) * 3600
    cursor = await conn.execute(
        "SELECT timestamp,requested_model,model,status,prompt_tokens,"
        "completion_tokens,cached_tokens,route_reason,route_tier "
        "FROM rollouts WHERE timestamp>=? ORDER BY timestamp",
        (since,),
    )
    rows = [dict(r) for r in await cursor.fetchall()]
    await conn.commit()
    auto = [r for r in rows if r.get("requested_model") == "auto"]
    snap = await conn.execute(
        "SELECT provider,window,utilization,observed_at,source FROM quota_snapshots "
        "WHERE id IN (SELECT MAX(id) FROM quota_snapshots GROUP BY provider,window)"
    )
    plans = []
    oldest = None
    for row in await snap.fetchall():
        age = int(now - row["observed_at"]) if row["observed_at"] else None
        if age is not None:
            oldest = age if oldest is None else max(oldest, age)
        plans.append({
            "provider": row["provider"],
            "window": row["window"],
            "used_percent": row["utilization"],
            "age_s": age,
            "source": row["source"],
        })
    await conn.commit()
    return {
        "hours": hours,
        "generated_at": now,
        "all": summarize(rows),
        "auto": summarize(auto),
        "series": series(auto, hours=hours, now=now),
        "plans": plans,
        "quota_snapshot_age_s": oldest,
        "caveat": "list prices, not subscription burn; token counts held constant",
        "skipped": (
            "Prompt shrinking is not applied. This traffic's prefix cache is worth "
            "more than the tokens those techniques remove: breaking the prefix costs "
            "about 5.5x the input bill, and break-even needs an 80% shrink. "
            "Exact-match response cache does not apply to agent traffic. "
            "The coder vLLM stays without prefix caching: it is a hybrid model with "
            "speculative decoding, which this vLLM does not support together, and "
            "its KV pool is already smaller than the 64k window."
        ),
    }
