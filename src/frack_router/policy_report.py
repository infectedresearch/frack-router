"""Detectors for Auto policy v2 (spec C8), read from the small auto_policy_turns table.

Each threshold guards one way the policy could quietly regress: rewrites
creeping back (failure-turn cache hit), jumps returning (model change on
failure), capture returning (pricey share), B2 pinning a stuck model (streak
p90), or effort inflating cost (high share). A thin window never pages.
"""
from __future__ import annotations

import statistics
import time
from typing import Any

MIN_SAMPLES = 50
PRICEY = frozenset({"gpt-5.6-sol", "claude-opus-5", "claude-opus-5-5", "gpt-6-astra", "claude-fable-5-1"})
THRESHOLDS = {
    "failure_turn_cache_hit_median_min": 0.90,
    "model_change_on_failure_rate_max": 0.02,
    "pricey_share_max": 0.25,
    "streak_p90_max": 8,
    "high_effort_share_max": 0.05,
}


def _p90(values: list[float]) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    return values[min(len(values) - 1, int(0.9 * (len(values) - 1)))]


async def auto_policy_report(conn, *, hours: float = 6.0, now: float | None = None) -> dict[str, Any]:
    since = (now or time.time()) - hours * 3600
    cursor = await conn.execute(
        "SELECT timestamp, session_id, model, prev_model, status, route_reason, prompt_tokens, "
        "cached_tokens, streak, cache_state, effort, stage, rule, shadow_model, shadow_effort "
        "FROM auto_policy_turns WHERE timestamp > ? ORDER BY timestamp",
        (since,),
    )
    rows = [dict(r) for r in await cursor.fetchall()]
    ok = [r for r in rows if (r["status"] or 0) == 200]
    failure = [r for r in ok if (r["route_reason"] or "").startswith("failure")]
    large_failure = [r for r in failure if (r["prompt_tokens"] or 0) >= 20_000 and r["prev_model"]]
    hits = [min(1.0, (r["cached_tokens"] or 0) / r["prompt_tokens"]) for r in large_failure if r["prompt_tokens"]]
    changed = [r for r in large_failure if r["model"] != r["prev_model"]]
    streaks = [int(r["streak"] or 0) for r in ok]
    by_session_max: dict[str, int] = {}
    for idx, r in enumerate(ok):
        sid = r["session_id"] or f"_anon_{idx}"
        val = int(r["streak"] or 0)
        if val > by_session_max.get(sid, -1):
            by_session_max[sid] = val
    session_streaks = list(by_session_max.values())
    rules: dict[str, int] = {}
    for r in rows:
        if r["rule"]:
            rules[r["rule"]] = rules.get(r["rule"], 0) + 1
    stages = {r["stage"] for r in rows if r["stage"]}
    metrics = {
        "window_hours": hours,
        "turns": len(ok),
        "sessions": len(session_streaks),
        "failure_turns_large_prefix": len(large_failure),
        "failure_turn_cache_hit_median": round(statistics.median(hits), 3) if hits else None,
        "model_change_on_failure_rate": round(len(changed) / len(large_failure), 4) if large_failure else None,
        "pricey_share": round(sum(1 for r in ok if r["model"] in PRICEY) / len(ok), 3) if ok else None,
        "streak_p90": _p90(session_streaks) if session_streaks else None,
        "turn_streak_p90": _p90(streaks) if streaks else None,
        "high_effort_share": round(sum(1 for r in ok if r["effort"] == "high") / len(ok), 4) if ok else None,
        "cold_share": round(sum(1 for r in ok if r["cache_state"] == "COLD") / len(ok), 4) if ok else None,
        "would": rules,
        "stages_seen": sorted(stages),
    }
    alerts: list[str] = []
    if len(ok) >= MIN_SAMPLES:
        if len(large_failure) >= MIN_SAMPLES:
            if metrics["failure_turn_cache_hit_median"] < THRESHOLDS["failure_turn_cache_hit_median_min"]:
                alerts.append(f"failure-turn cache hit median {metrics['failure_turn_cache_hit_median']:.0%} < 90%")
            if metrics["model_change_on_failure_rate"] > THRESHOLDS["model_change_on_failure_rate_max"]:
                alerts.append(f"model changed on {metrics['model_change_on_failure_rate']:.1%} of large-prefix failure turns (> 2%)")
        if metrics["pricey_share"] > THRESHOLDS["pricey_share_max"]:
            alerts.append(f"pricey-model share {metrics['pricey_share']:.0%} > 25%")
        if metrics["streak_p90"] > THRESHOLDS["streak_p90_max"]:
            alerts.append(f"streak p90 {metrics['streak_p90']} > 8")
        if metrics["high_effort_share"] > THRESHOLDS["high_effort_share_max"]:
            alerts.append(f"high-effort share {metrics['high_effort_share']:.1%} > 5%")
    return {"ok": not alerts, "alerts": alerts, "metrics": metrics, "thresholds": THRESHOLDS,
            "min_samples": MIN_SAMPLES}
