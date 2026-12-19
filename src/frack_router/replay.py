"""Offline counterfactual replay over stored captures.

Answers "what would this traffic have cost under a different routing policy"
using only data already on disk. No network, no provider calls, no quota: it
re-prices real recorded token counts against a local rate table.

Two honest limits, stated wherever results are printed:

* Token counts are held constant. A cheaper model may need more turns, which
  replay cannot observe. Turn-count effects need a live A/B.
* List prices are not subscription burn. On plan-based accounts these ratios
  are indicative, not billing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .auto_route import UNIVERSAL_TIERS, choose_universal
from .capture_codec import decode_json

# models.dev list prices, $/MTok: (input, cache_read, cache_write, output).
RATES: dict[str, tuple[float, float, float, float]] = {
    "qwen3.8-27b": (0, 0, 0, 0),
    "qwen3.5-35b": (0, 0, 0, 0),
    "qwen3.8-uncensored": (0, 0, 0, 0),
    "gpt-6-luna": (0.1, 0.01, 0.125, 0.5),
    "gpt-5.6-luna": (0.2, 0.02, 0.25, 1.25),
    "gpt-5.4-mini": (0.75, 0.075, 0.75, 4.5),
    "claude-haiku-4-5": (1, 0.1, 1.25, 5),
    "claude-haiku-5-5": (0.1, 0.01, 0.125, 0.5),
    "gpt-6.1-terra": (1, 0.1, 1.25, 6),
    "grok-4.3": (1.25, 0.2, 1.25, 2.5),
    "grok-4.3-api": (1.25, 0.2, 1.25, 2.5),
    "claude-sonnet-5": (2, 0.2, 2.5, 10),
    "claude-sonnet-5-5": (2, 0.2, 2.5, 10),
    "gpt-6-sol": (2, 0.2, 2.5, 12),
    "gpt-6.1-sol": (2, 0.2, 2.5, 12),
    "grok-4.20-0309-non-reasoning": (2, 0.2, 2, 6),
    "grok-4.7": (2, 0.5, 2, 6),
    "grok-4.7-api": (2, 0.5, 2, 6),
    "grok-4.6": (2, 0.5, 2, 6),
    "grok-4.6-api": (2, 0.5, 2, 6),
    "grok-4.5": (2, 0.3, 2, 6),
    "grok-4.5-api": (2, 0.3, 2, 6),
    "gpt-5.4": (2.5, 0.25, 2.5, 15),
    "claude-sonnet-4-6": (3, 0.3, 3.75, 15),
    "gpt-5.6-sol": (4, 0.4, 5, 20),
    "claude-opus-5": (5, 0.5, 6.25, 25),
    "claude-opus-5-5": (4, 0.2, 5, 20),
    "claude-sonnet-4-5": (3, 0.3, 3.75, 15),
    "gpt-5.3-codex-spark": (1.75, 0.175, 1.75, 14),
    "gpt-5.6-terra": (2, 0.2, 2.5, 12),
    "gpt-6-astra": (10, 1, 12.5, 50),
    "gpt-6.2-astra": (8, 0.4, 10, 40),
    "gpt-6.2-sol": (2, 0.1, 2.5, 10),
    "gpt-6.2-astra-healthcare": (8, 0.4, 10, 40),
    "gpt-6.2-sol-healthcare": (2, 0.1, 2.5, 10),
    "gpt-6.1-sol-healthcare": (2, 0.1, 2, 10),  # no separate cache-write price listed
    "claude-fable-5-1": (10, 0.25, 12.5, 50),
    "claude-fable-5-2": (8, 0.8, 10, 40),
}
CONTEXT: dict[str, int] = {
    "qwen3.8-27b": 65_536, "qwen3.5-35b": 24_576, "qwen3.8-uncensored": 16_384,
    "gpt-6-luna": 1_050_000, "gpt-5.6-luna": 1_050_000,
    "gpt-6-sol": 1_050_000, "gpt-6.1-sol": 1_050_000,
    "gpt-6.2-sol": 1_050_000, "gpt-6.2-astra": 1_050_000,
    "gpt-5.6-terra": 1_050_000, "gpt-6.1-terra": 1_050_000,
    "gpt-5.4-mini": 400_000, "claude-haiku-4-5": 200_000, "claude-haiku-5-5": 1_000_000,
    "grok-4.3": 1_000_000, "grok-4.20-0309-non-reasoning": 2_000_000,
    "claude-sonnet-5": 1_000_000, "claude-sonnet-5-5": 1_000_000,
    "grok-4.7": 500_000, "grok-4.7-api": 500_000,
    "grok-4.6": 500_000, "grok-4.6-api": 500_000, "grok-4.5": 500_000, "grok-4.5-api": 500_000,
    "grok-4.3-api": 1_000_000,
    "gpt-5.4": 1_050_000, "claude-sonnet-4-6": 1_000_000, "gpt-5.6-sol": 1_050_000,
    "claude-opus-5": 1_000_000, "claude-opus-5-5": 1_000_000,
    "gpt-6-astra": 1_050_000, "claude-fable-5-1": 1_000_000, "claude-fable-5-2": 1_000_000,
}
PROVIDER = {
    m: ("anthropic" if m.startswith("claude") else "openai" if m.startswith("gpt")
        else "xai_api" if m.endswith("-api") and m.startswith("grok")
        else "xai" if m.startswith("grok") else "local")
    for m in RATES
}
INPUT_RATE = {m: r[0] for m, r in RATES.items()}
LADDER = {m for _, models in UNIVERSAL_TIERS for m in models if m in RATES}

CAVEATS = (
    "token counts held constant (a cheaper model may need more turns); "
    "list prices, not subscription burn"
)


@dataclass
class Row:
    model: str
    uncached: int
    cache_read: int
    cache_write: int
    output: int
    prompt_tokens: int
    session_id: str
    messages: list[Any]


def _rates_for_prompt(model: str, prompt: int):
    # models.dev explicit context tier (2026-11-25), full-request rates.
    if prompt > 272_000:
        if model in ("gpt-6.2-astra", "gpt-6.2-astra-healthcare"):
            return (16, 0.8, 20, 60)
        if model == "gpt-6.1-sol-healthcare":
            return (4, 0.2, 4, 15)
        if model in ("gpt-6.2-sol", "gpt-6.2-sol-healthcare"):
            return (4, 0.2, 5, 15)
    return RATES.get(model)


def cost_of(model: str, row: Row) -> float:
    rate = _rates_for_prompt(model, row.prompt_tokens)
    if rate is None:
        return 0.0
    inp, read, write, out = rate
    return (row.uncached * inp + row.cache_read * read
            + row.cache_write * write + row.output * out) / 1e6


async def load_rows(conn, *, limit: int | None = None, since: float | None = None) -> list[Row]:
    sql = (
        "SELECT model,prompt_tokens,completion_tokens,cached_tokens,usage_json,"
        "request_json,session_id FROM rollouts WHERE status=200 "
        "AND request_json IS NOT NULL AND model IN (%s)" % ",".join("?" * len(RATES))
    )
    params: list[Any] = list(RATES)
    if since is not None:
        sql += " AND timestamp>=?"
        params.append(since)
    sql += " ORDER BY timestamp"
    if limit:
        sql += f" LIMIT {int(limit)}"
    out: list[Row] = []
    cursor = await conn.execute(sql, params)
    for raw in await cursor.fetchall():
        row = dict(raw)
        usage = json.loads(row["usage_json"] or "null") or {}
        details = usage.get("prompt_tokens_details") or {}
        prompt = int(row["prompt_tokens"] or 0)
        read = int(row["cached_tokens"] or details.get("cached_tokens") or 0)
        write = int(details.get("cache_creation_tokens") or 0)
        body = decode_json(row["request_json"]) or {}
        out.append(Row(
            model=row["model"], uncached=max(0, prompt - read - write),
            cache_read=read, cache_write=write,
            output=int(row["completion_tokens"] or 0), prompt_tokens=prompt,
            session_id=row["session_id"] or "-",
            messages=body.get("messages") or [],
        ))
    return out


def replay(rows: list[Row]) -> dict[str, Any]:
    """Price the recorded traffic as-routed and under the current auto policy."""
    actual = counterfactual = 0.0
    moved = 0
    tiers: dict[str, int] = {}
    reasons: dict[str, int] = {}
    per_model: dict[str, dict[str, float]] = {}
    sticky: dict[str, str] = {}
    for row in rows:
        decision = choose_universal(
            row.messages, available=set(LADDER), provider_of=PROVIDER,
            sticky=sticky.get(row.session_id), context_of=CONTEXT,
            prompt_tokens=row.prompt_tokens, rate_of=INPUT_RATE,
        )
        sticky[row.session_id] = decision.model
        was = cost_of(row.model, row)
        now = cost_of(decision.model, row)
        actual += was
        counterfactual += now
        moved += decision.model != row.model
        tiers[decision.tier] = tiers.get(decision.tier, 0) + 1
        base = decision.reason.split("_cache_retained")[0]
        reasons[base] = reasons.get(base, 0) + 1
        entry = per_model.setdefault(row.model, {"n": 0, "actual": 0.0, "replayed": 0.0})
        entry["n"] += 1
        entry["actual"] += was
        entry["replayed"] += now
    saved = actual - counterfactual
    return {
        "requests": len(rows),
        "actual_usd": round(actual, 2),
        "auto_usd": round(counterfactual, 2),
        "saved_usd": round(saved, 2),
        "saved_pct": round(100 * saved / actual, 1) if actual else 0.0,
        "rerouted": moved,
        "rerouted_pct": round(100 * moved / len(rows), 1) if rows else 0.0,
        "tiers": dict(sorted(tiers.items(), key=lambda kv: -kv[1])),
        "reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
        "per_model": {
            m: {"requests": int(v["n"]), "actual_usd": round(v["actual"], 2),
                "auto_usd": round(v["replayed"], 2)}
            for m, v in sorted(per_model.items(), key=lambda kv: -kv[1]["actual"])
        },
        "caveats": CAVEATS,
    }


async def quality_signals(conn) -> dict[str, Any]:
    """Observational quality proxy from stored episode labels.

    Correlational only: the model was chosen *because* of the task, so a higher
    correction rate on a stronger model may reflect harder work rather than
    worse output. Useful as a smoke test, not as causal evidence.
    """
    cursor = await conn.execute(
        "SELECT routed_model, label, COUNT(*) n, AVG(requests) avg_requests "
        "FROM episodes WHERE routed_model IS NOT NULL AND routed_model!='' "
        "GROUP BY routed_model, label")
    rows = [dict(r) for r in await cursor.fetchall()]
    per: dict[str, dict[str, Any]] = {}
    for row in rows:
        entry = per.setdefault(row["routed_model"], {
            "episodes": 0, "labels": {}, "turns_weighted": 0.0})
        entry["episodes"] += row["n"]
        entry["labels"][row["label"]] = row["n"]
        entry["turns_weighted"] += (row["avg_requests"] or 0) * row["n"]
    out = {}
    for model, entry in per.items():
        total = entry["episodes"]
        labels = entry["labels"]
        graded = sum(labels.get(k, 0) for k in ("pass", "fail", "correction"))
        out[model] = {
            "episodes": total,
            "labels": labels,
            "avg_turns_per_episode": round(entry["turns_weighted"] / total, 1) if total else 0,
            "fail_or_correction_pct": (
                round(100 * (labels.get("fail", 0) + labels.get("correction", 0)) / graded, 1)
                if graded else None
            ),
            "graded_episodes": graded,
        }
    return {
        "note": "correlational: model choice was caused by the task, not randomised",
        "models": dict(sorted(out.items(), key=lambda kv: -kv[1]["episodes"])),
    }


_TIER_INDEX = {name: i for i, (name, _) in enumerate(UNIVERSAL_TIERS)}
_TIER_MODEL = {name: models[0] for name, models in UNIVERSAL_TIERS if models}
_GRADED = frozenset({"pass", "fail", "correction"})
_BAD = frozenset({"fail", "correction"})
_PHASE3_GROUPS = ("default", "easy_read_prompt", "advanced_complexity")
_PHASE3_MIN_ELIGIBLE = 200
_PHASE3_MIN_GRADED = 100
_PHASE3_MIN_PER_GROUP = 30
_PHASE3_MIN_SHIFT_GRADED = 20
_PHASE3_UP_BAD_SLACK = 10.0

DECIDER_CAVEATS = (
    "offline only: no provider calls and no routing change; "
    "token counts held constant; list prices, not subscription burn; "
    "quality labels are correlational, not causal"
)


def reason_group(reason: str | None) -> str:
    return (reason or "unknown").split("_cache_retained")[0]


def _list_cost(model: str | None, prompt: int, output: int) -> float | None:
    rate = _rates_for_prompt(model or "", prompt)
    if rate is None:
        return None
    return (max(0, prompt) * rate[0] + max(0, output) * rate[3]) / 1e6


def _pct(part: int, whole: int) -> float | None:
    if not whole:
        return None
    return round(100 * part / whole, 1)


def _bucket() -> dict[str, Any]:
    return {
        "episodes": 0, "graded": 0, "agree": 0, "up": 0, "down": 0,
        "graded_agree": 0, "graded_up": 0, "graded_down": 0,
        "bad_agree": 0, "bad_up": 0, "bad_down": 0,
        "actual_usd": 0.0, "decider_usd": 0.0, "priced": 0,
    }


def _finish_bucket(raw: dict[str, Any]) -> dict[str, Any]:
    return {
        "episodes": raw["episodes"],
        "graded": raw["graded"],
        "agree": raw["agree"],
        "up": raw["up"],
        "down": raw["down"],
        "agree_pct": _pct(raw["agree"], raw["episodes"]),
        "bad_pct_agree": _pct(raw["bad_agree"], raw["graded_agree"]),
        "bad_pct_up": _pct(raw["bad_up"], raw["graded_up"]),
        "bad_pct_down": _pct(raw["bad_down"], raw["graded_down"]),
        "actual_usd": round(raw["actual_usd"], 2),
        "decider_usd": round(raw["decider_usd"], 2),
        "delta_usd": round(raw["decider_usd"] - raw["actual_usd"], 2),
        "priced": raw["priced"],
    }


def _phase3(overall: dict[str, Any], groups: dict[str, dict[str, Any]]) -> dict[str, Any]:
    blockers: list[str] = []
    if overall["episodes"] < _PHASE3_MIN_ELIGIBLE:
        blockers.append(
            f"eligible episodes {overall['episodes']} < {_PHASE3_MIN_ELIGIBLE}"
        )
    if overall["graded"] < _PHASE3_MIN_GRADED:
        blockers.append(f"graded episodes {overall['graded']} < {_PHASE3_MIN_GRADED}")
    for name in _PHASE3_GROUPS:
        count = groups.get(name, {}).get("episodes", 0)
        if count < _PHASE3_MIN_PER_GROUP:
            blockers.append(f"{name} has {count} episodes < {_PHASE3_MIN_PER_GROUP}")
    agree_bad = overall.get("bad_pct_agree")
    up_bad = overall.get("bad_pct_up")
    agree_n = overall.get("graded_agree", 0)
    up_n = overall.get("graded_up", 0)
    if agree_n >= _PHASE3_MIN_SHIFT_GRADED and up_n >= _PHASE3_MIN_SHIFT_GRADED:
        if agree_bad is not None and up_bad is not None and up_bad > agree_bad + _PHASE3_UP_BAD_SLACK:
            blockers.append(
                f"upshift bad rate {up_bad}% exceeds agreement {agree_bad}% "
                f"by more than {_PHASE3_UP_BAD_SLACK:g} points"
            )
    elif up_n < _PHASE3_MIN_SHIFT_GRADED:
        blockers.append(
            f"graded upshifts {up_n} < {_PHASE3_MIN_SHIFT_GRADED}; "
            "cannot rule out a harmful upshift"
        )
    return {
        "ready": not blockers,
        "blockers": blockers,
        "note": "offline gate only; a pass still does not enable live routing",
    }


def decider_replay(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Price stored decider shadow tiers against the policy that actually ran."""
    excluded = unusable = 0
    overall = _bucket()
    grouped: dict[str, dict[str, Any]] = {}
    for row in rows:
        group = reason_group(row.get("route_reason"))
        if group == "context_risk" or group.startswith("context_risk"):
            excluded += 1
            continue
        policy = row.get("route_tier")
        decider = row.get("decider_tier")
        if policy not in _TIER_INDEX or decider not in _TIER_INDEX:
            unusable += 1
            continue
        delta = _TIER_INDEX[decider] - _TIER_INDEX[policy]
        shift = "agree" if delta == 0 else "up" if delta > 0 else "down"
        label = row.get("label")
        graded = label in _GRADED
        bad = label in _BAD
        actual = _list_cost(row.get("routed_model"), int(row.get("prompt_tokens") or 0), int(row.get("completion_tokens") or 0))
        proposed = _list_cost(
            _TIER_MODEL.get(decider),
            int(row.get("prompt_tokens") or 0),
            int(row.get("completion_tokens") or 0),
        )
        for bucket in (overall, grouped.setdefault(group, _bucket())):
            bucket["episodes"] += 1
            bucket[shift] += 1
            if graded:
                bucket["graded"] += 1
                bucket[f"graded_{shift}"] += 1
                if bad:
                    bucket[f"bad_{shift}"] += 1
            if actual is not None and proposed is not None:
                bucket["actual_usd"] += actual
                bucket["decider_usd"] += proposed
                bucket["priced"] += 1
    finished = {name: _finish_bucket(bucket) for name, bucket in grouped.items()}
    summary = _finish_bucket(overall)
    summary["graded_agree"] = overall["graded_agree"]
    summary["graded_up"] = overall["graded_up"]
    return {
        "eligible": summary["episodes"],
        "excluded_context_risk": excluded,
        "unusable": unusable,
        "overall": summary,
        "groups": dict(sorted(finished.items(), key=lambda kv: -kv[1]["episodes"])),
        "phase3": _phase3(summary, finished),
        "caveats": DECIDER_CAVEATS,
    }


async def load_decider_rows(conn, *, since: float | None = None) -> list[dict[str, Any]]:
    sql = (
        "SELECT d.session_id, d.episode_index, d.route_reason, d.route_tier, d.decider_json, "
        "e.label, e.routed_model, e.prompt_tokens, e.completion_tokens "
        "FROM decider_episodes d "
        "LEFT JOIN episodes e ON e.session_id = d.session_id AND e.episode_index = d.episode_index"
    )
    params: list[Any] = []
    if since is not None:
        sql += " WHERE d.observed_at >= ?"
        params.append(since)
    cursor = await conn.execute(sql, params)
    out: list[dict[str, Any]] = []
    for raw in await cursor.fetchall():
        row = dict(raw)
        try:
            shadow = json.loads(row.pop("decider_json") or "null") or {}
        except ValueError:
            shadow = {}
        row["decider_tier"] = shadow.get("tier") if isinstance(shadow, dict) else None
        row["confidence"] = shadow.get("confidence") if isinstance(shadow, dict) else None
        out.append(row)
    return out
