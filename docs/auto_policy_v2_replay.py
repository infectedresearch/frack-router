"""Offline replay of the Auto routing policy v2 (auto-routing-policy-spec.md B1-B8)
over recorded Auto turns. Read-only. No network. Nothing in the router changes.

For every recorded turn we know the transcript the client sent, the tokens the
provider counted, timestamps, and what the v1 router actually did. We re-decide
each turn with the v2 rules, carrying v2's own sticky/effort/cache state through
the session, and price both tracks with the same list rates.

What this can show: which v2 rules fire, how often, and what the recorded tokens
would have cost under v2 routing. What it cannot show: whether a different model
would have produced a different transcript. Historical futures are fixed.
"""
from __future__ import annotations

import collections
import json
import os
import re
import sqlite3
import statistics
import sys
import time
from pathlib import Path

import frack_router.capture_codec as cc
from frack_router.auto_route import (
    FAILURE_WINDOW, LARGE_PREFIX_TOKENS, _FAIL, _PASS, _INSPECTION_TOOLS,
    _is_real_failure, _text, current_episode_messages, episode_parts,
    is_correction, opening_user_text, tool_failure_signal, failure_persisted,
)
from frack_router.proxy import MODEL_INPUT_RATE

DB = "file:data/frack.db?mode=ro"
OUT = Path(os.environ.get("REPLAY_OUT", "."))
DAYS = int(os.environ.get("REPLAY_DAYS", "12"))
SESSION_LIMIT = int(os.environ.get("REPLAY_SESSIONS", "0"))  # 0 = all

# ---- spec constants (C6), unchanged ----------------------------------------
K_BREAK = 10
K_BREAK_JUMP = 5
RELEASE_RATE_RATIO = 1.5
RELEASE_MIN_TURNS = 20
COMPACTION_SHRINK = 0.7
CACHE_TTL = {"anthropic": 300, "openai": 600, "antigravity": 300, "xai": 300, "local": 300}
TTL_OVERRIDE = os.environ.get("REPLAY_TTL_OPENAI")  # sensitivity only
if TTL_OVERRIDE:
    CACHE_TTL["openai"] = int(TTL_OVERRIDE)
WORKHORSE_ORDER = ("claude-sonnet-5", "gpt-6.1-sol", "gpt-6-sol", "grok-4.7")  # B1
STRONG_OR_WORKHORSE = WORKHORSE_ORDER + ("gpt-5.6-sol", "claude-opus-5", "grok-4.5")
FAILURE_REASONS = {"failure_first", "failure_or_correction"}
FREE_REASONS = {"easy_read_prompt", "read_only_tool_loop"}
AVAILABILITY_REASONS = ()  # no_model_available->gpt-5.6-sol was the fallback bug fixed in 7922496; not mirrored
PRICEY = {"gpt-5.6-sol", "claude-opus-5", "gpt-6-astra", "claude-fable-5-1", "claude-opus-5-5"}


def provider(model: str | None) -> str:
    m = model or ""
    if m.startswith("claude"): return "anthropic"
    if m.startswith("gpt"): return "openai"
    if m.startswith("grok"): return "xai"
    if m.startswith("gemini"): return "antigravity"
    return "local"


def rate(model: str | None) -> float | None:
    return MODEL_INPUT_RATE.get(model or "")


def cost(model: str, prompt: int, cached: int, out: int) -> float | None:
    r = rate(model)
    if r is None:
        return None
    cached = min(cached or 0, prompt or 0)
    return (max(0, (prompt or 0) - cached) * r + cached * r * 0.1 + (out or 0) * r * 3) / 1e6


# ---- B7: verifier precision -------------------------------------------------
_READONLY_CMD = re.compile(
    r"^\s*(?:sudo\s+)?(?:grep|rg|cat|head|tail|less|sed\s+-n|awk|journalctl|ls|find|wc|stat|"
    r"git\s+(?:log|diff|show|status|blame))\b"
)
_LISTING_LINE = re.compile(r"^\s*\d+[:-]")
_SHELL_TOOLS = {"bash", "shell", "execute", "run_command", "exec"}


def tool_calls(messages) -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    for msg in messages or []:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            fn = call.get("function") or {}
            name = str(fn.get("name") or call.get("name") or "").lower().split(".")[-1]
            cmd = ""
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    cmd = str((json.loads(args) or {}).get("command") or "")
                except Exception:
                    cmd = ""
            elif isinstance(args, dict):
                cmd = str(args.get("command") or "")
            cid = str(call.get("id") or "")
            if cid and name:
                out[cid] = (name, cmd)
    return out


def inspection_v2(msg: dict, calls: dict[str, tuple[str, str]]) -> bool:
    name, cmd = calls.get(str(msg.get("tool_call_id") or ""), (str(msg.get("name") or ""), ""))
    name = name.lower().split(".")[-1]
    if name in _INSPECTION_TOOLS:
        return True
    return name in _SHELL_TOOLS and bool(_READONLY_CMD.match(cmd))


def real_failure_v2(text: str, m: re.Match) -> bool:
    if not _is_real_failure(text, m):
        return False
    ls = text.rfind("\n", 0, m.start()) + 1
    le = text.find("\n", m.end())
    line = text[ls: le if le != -1 else len(text)]
    if _LISTING_LINE.match(line) or '"ok": true' in line:
        return False
    return True


def failing(text: str, v2: bool) -> bool:
    fail = [m for m in _FAIL.finditer(text) if (real_failure_v2(text, m) if v2 else _is_real_failure(text, m))]
    passed = list(_PASS.finditer(text))
    return bool(fail) and (not passed or fail[-1].start() > passed[-1].start())


def episode_failure_features(ep: list, v2: bool) -> dict:
    """streak_position (B3): verified failures, one per assistant action; plus live/persisted."""
    calls = tool_calls(ep)
    streak = 0
    pending_action = False
    saw_fail = False
    answered = False
    persisted = False
    recent: list[bool] = []
    for msg in ep:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "assistant":
            pending_action = True
            if saw_fail:
                answered = True
            continue
        if role != "tool":
            continue
        if v2:
            insp = inspection_v2(msg, calls)
        else:
            name = str(msg.get("name") or calls.get(str(msg.get("tool_call_id") or ""), ("", ""))[0])
            insp = name.lower().split(".")[-1] in _INSPECTION_TOOLS
        if insp:
            continue
        text = _text(msg.get("content"))
        f = failing(text, v2)
        recent.append(f)
        if f:
            if pending_action:
                streak += 1
                pending_action = False
            if answered:
                persisted = True
            saw_fail = True
        elif _PASS.search(text):
            saw_fail = False
            answered = False
    live = any(recent[-FAILURE_WINDOW:])
    return {"streak": streak, "live": live, "persisted": persisted}


# ---- session simulation -----------------------------------------------------
class Sim:
    def __init__(self):
        self.model: str | None = None
        self.effort = "medium"
        self.prev_ts: float | None = None
        self.prev_prompt = 0
        self.forks: dict[tuple[str, str], tuple[float, int]] = {}  # (model,effort) -> (ts, prompt)
        self.turns = 0
        self.ep_fail: dict[int, int] = collections.defaultdict(int)
        self.ep_last = 0
        # Spec gap: streak_position keeps counting after a breaker jump. Count from the jump.
        self.jump_ep = -1
        self.streak_base = 0


def base_reason(r: str) -> str:
    r = (r or "").replace("_cache_retained", "")
    for suffix in ("_cold", "_strong", "_workhorse", "_frontier", "_cheap", "_free", "_unlisted", "_fallback", "_profile"):
        if r.endswith(suffix):
            r = r[: -len(suffix)]
    return r


def cheapest_workhorse(exclude_provider: str | None = None) -> str:
    for m in WORKHORSE_ORDER:  # quota unknown in replay: assume headroom (documented)
        if exclude_provider and provider(m) == exclude_provider:
            continue
        return m
    return WORKHORSE_ORDER[0]


def breaker_target(sticky: str) -> str:
    p = provider(sticky)
    for m in sorted(STRONG_OR_WORKHORSE, key=lambda m: (rate(m) or 99, STRONG_OR_WORKHORSE.index(m))):
        if provider(m) != p:
            return m
    return sticky


def decide(sim: Sim, turn: dict, feat2: dict, ep_index: int, is_boundary: bool, correction: bool) -> dict:
    """Return the v2 decision for this turn. Mutates nothing."""
    p = turn["prompt_tokens"] or 0
    ts = turn["timestamp"]
    fact_reason = base_reason(turn["route_reason"])
    # v2 reason: failure classification re-derived with the B7-filtered verifier
    if fact_reason in FAILURE_REASONS or feat2["persisted"] or feat2["live"]:
        if correction or feat2["persisted"]:
            reason = "failure_or_correction"
        elif feat2["live"]:
            reason = "failure_first"
        else:
            reason = "default"  # B7 removed the only failure evidence
    else:
        reason = fact_reason
    streak = feat2["streak"] - (sim.streak_base if sim.jump_ep == ep_index else 0)
    sticky = sim.model
    prov = provider(sticky)
    idle = (ts - sim.prev_ts) if sim.prev_ts is not None else None
    cold_reasons = []
    if sticky is None:
        cold_reasons.append("no_sticky")
    else:
        if idle is not None and idle > CACHE_TTL.get(prov, 300):
            cold_reasons.append("idle_ttl")
        if sim.prev_prompt and p < COMPACTION_SHRINK * sim.prev_prompt:
            cold_reasons.append("compaction")
    cold = bool(cold_reasons)
    uncertain_cold = cold_reasons == ["idle_ttl"] and prov == "openai" and idle is not None and idle <= 1500

    d = {"reason": reason, "streak": streak, "cold": cold, "cold_reasons": cold_reasons,
         "uncertain_cold": uncertain_cold, "rule": None, "model": sticky, "effort": sim.effort,
         "fact_reason": fact_reason}

    # Availability-driven factual switches we cannot re-derive (quota/window): mirror them.
    rr = turn["route_reason"] or ""
    if sticky and any(k in rr for k in AVAILABILITY_REASONS) and turn["model"] != sticky:
        d.update(rule="mirror_availability", model=turn["model"], effort="medium")
        return d

    # B1: no sticky
    if sticky is None:
        if fact_reason in FREE_REASONS and rate(turn["model"]) == 0.0:
            d.update(rule="B1_free_tier_as_v1", model=turn["model"], effort="medium")
        else:
            d.update(rule="B1_start", model=cheapest_workhorse(), effort="medium")
        return d

    # B4: release at a clean episode boundary
    if is_boundary and not correction and sim.turns >= RELEASE_MIN_TURNS:
        cheap = cheapest_workhorse()
        rs, rc = rate(sticky), rate(cheap)
        prev_fail = sim.ep_fail.get(ep_index - 1, 0)
        if rs is not None and rc is not None and rs >= RELEASE_RATE_RATIO * rc and prev_fail == 0 and streak == 0:
            d.update(rule="B4_release", model=cheap, effort="medium")
            return d

    # B5: cold
    if cold:
        if streak >= 1:
            eff = "high" if (feat2["live"] and prov in ("openai", "anthropic")) else "medium"
            d.update(rule="B5_cold_midstreak_keep", model=sticky, effort=eff)
        else:
            d.update(rule="B5_cold_fresh_ladder", model=cheapest_workhorse(), effort="medium")
        return d

    # failure handling on a warm cache
    if reason in FAILURE_REASONS:
        if p >= LARGE_PREFIX_TOKENS:
            if streak >= K_BREAK + K_BREAK_JUMP and sim.jump_ep != ep_index:
                d.update(rule="B3_breaker_jump", model=breaker_target(sticky), effort="medium")
            elif streak >= K_BREAK:
                d.update(rule="B3_breaker_high", model=sticky, effort="high")
            else:
                d.update(rule="B2_retain", model=sticky, effort=sim.effort)
        else:
            # Below LARGE_PREFIX the spec leaves v1 behaviour: a confirmed failure escalates.
            if reason == "failure_or_correction" and sticky not in PRICEY:
                d.update(rule="v1_small_prefix_escalate", model="gpt-5.6-sol", effort="medium")
            else:
                d.update(rule="v1_small_prefix_keep", model=sticky, effort=sim.effort)
        return d

    # non-failure reasons: v1 keeps the sticky (cache-retained damping); same here
    d.update(rule="keep_sticky", model=sticky, effort=sim.effort)
    return d


def run():
    t0 = time.time()
    db = sqlite3.connect(DB, uri=True)
    db.execute("pragma query_only=1")
    db.row_factory = sqlite3.Row
    meta = db.execute(
        "select id, rid, session_id, timestamp, model, route_reason, status, prompt_tokens, cached_tokens, "
        "completion_tokens, route_attempts_json from rollouts where requested_model='auto' and session_id is not null "
        "and session_id!='' and timestamp > strftime('%s','now') - ? * 86400 order by session_id, timestamp, id",
        (DAYS,)).fetchall()
    db.close()
    by: dict[str, list] = collections.defaultdict(list)
    for r in meta:
        by[r["session_id"]].append(dict(r))
    sessions = list(by.items())
    if SESSION_LIMIT:
        sessions = sorted(sessions, key=lambda kv: -len(kv[1]))[:SESSION_LIMIT]
    print(f"loaded {len(meta)} turns / {len(by)} sessions in {time.time()-t0:.0f}s; replaying {len(sessions)} sessions", flush=True)

    rules = collections.Counter()
    cold_reasons = collections.Counter()
    per_session = []
    totals = collections.Counter()
    model_turns_fact = collections.Counter()
    model_turns_sim = collections.Counter()
    effort_sim = collections.Counter()
    streak_hist = collections.Counter()
    b7_diff = collections.Counter()
    unpriced = collections.Counter()
    switch_fact = switch_sim = 0
    uncertain_cold_turns = 0
    uncertain_cold_cost = 0.0
    turn_rows = []
    done = 0

    for sid, turns in sessions:
        sim = Sim()
        fact_prev_model = None
        fact_prev_prompt = 0
        s_cost_f = s_cost_s = 0.0
        s_rules = collections.Counter()
        con = sqlite3.connect(DB, uri=True)
        con.execute("pragma query_only=1")
        for t in turns:
            row = con.execute("select inbound_json from rollouts where id=?", (t["id"],)).fetchone()
            try:
                body = cc.decode_json(row[0]) if row and row[0] else {}
            except Exception:
                body = {}
            msgs = body.get("messages") or []
            ep_index, ep = episode_parts(msgs)
            last_role = next((m.get("role") for m in reversed(msgs) if isinstance(m, dict)), None)
            is_boundary = last_role == "user"
            correction = is_correction(opening_user_text(msgs))
            feat1 = episode_failure_features(ep, v2=False)
            feat2 = episode_failure_features(ep, v2=True)
            if feat1["live"] != feat2["live"] or feat1["persisted"] != feat2["persisted"]:
                b7_diff["v1_failure_dropped_by_b7"] += 1
            if feat1["streak"] != feat2["streak"]:
                b7_diff["streak_changed"] += 1
            if (t["route_reason"] or "").startswith("failure") and not (feat2["live"] or feat2["persisted"]):
                b7_diff["fact_failure_turn_not_failure_v2"] += 1
            del body, msgs

            ok = int(t["status"] or 0) == 200
            d = decide(sim, t, feat2, ep_index, is_boundary, correction)
            rules[d["rule"]] += 1
            s_rules[d["rule"]] += 1
            for c in d["cold_reasons"]:
                cold_reasons[c] += 1
            streak_hist[min(feat2["streak"], 20)] += 1

            p, c, o = t["prompt_tokens"] or 0, t["cached_tokens"] or 0, t["completion_tokens"] or 0
            # factual cost
            cf = cost(t["model"], p, c, o) if ok else None
            if ok and cf is None:
                unpriced[t["model"]] += 1
            # simulated cache: warm fork -> reuse factual overlap if factual was warm, else prefix ≈ previous prompt
            key = (d["model"], d["effort"])
            fork = sim.forks.get(key)
            fork_warm = fork is not None and (t["timestamp"] - fork[0]) <= CACHE_TTL.get(provider(d["model"]), 300) \
                and p >= COMPACTION_SHRINK * fork[1]
            fact_warm = (t["model"] == fact_prev_model) and c > 0
            if fork_warm:
                c_sim = c if fact_warm else min(p, fact_prev_prompt)
            else:
                c_sim = 0
            cs = cost(d["model"], p, c_sim, o) if ok else None
            if ok and cs is None:
                unpriced[d["model"]] += 1
            if cf is not None and cs is not None:
                s_cost_f += cf
                s_cost_s += cs
                totals["priced_turns"] += 1
                if d["model"] != t["model"] and (rate(d["model"]) or 0) < (rate(t["model"]) or 0):
                    totals["cheaper_model_turns"] += 1
                    totals["cheaper_model_sim_cost"] += cs
                if d["uncertain_cold"] and not fork_warm:
                    uncertain_cold_turns += 1
                    uncertain_cold_cost += cs - cost(d["model"], p, min(p, fact_prev_prompt), o)
            if ok:
                model_turns_fact[t["model"]] += 1
                model_turns_sim[d["model"]] += 1
                effort_sim[d["effort"]] += 1
                if fact_prev_model and t["model"] != fact_prev_model:
                    switch_fact += 1
                if sim.model and d["model"] != sim.model:
                    switch_sim += 1
                if d["effort"] != sim.effort and d["model"] == sim.model:
                    totals["effort_forks"] += 1

            turn_rows.append({"sid": sid[-8:], "ts": t["timestamp"], "fact_model": t["model"], "fact_reason": t["route_reason"],
                              "sim_model": d["model"], "sim_effort": d["effort"], "rule": d["rule"], "streak": feat2["streak"],
                              "cold": d["cold_reasons"], "p": p, "c": c, "c_sim": c_sim, "cost_f": cf, "cost_s": cs,
                              "ep": ep_index, "boundary": is_boundary})
            # advance state
            if ok:
                if ep_index != sim.ep_last:
                    sim.ep_last = ep_index
                    if d["rule"] in ("B3_breaker_high",):
                        pass
                sim.ep_fail[ep_index] = max(sim.ep_fail[ep_index], feat2["streak"])
                if d["rule"] == "B3_breaker_jump":
                    sim.jump_ep, sim.streak_base = ep_index, feat2["streak"]
                sim.model, sim.effort = d["model"], d["effort"]
                # B3 "reset at next episode": effort returns to medium on the next boundary turn
                if is_boundary and d["rule"] not in ("B3_breaker_high",) and sim.effort == "high":
                    sim.effort = "medium"
                sim.prev_ts, sim.prev_prompt = t["timestamp"], p
                sim.forks[key] = (t["timestamp"], p)
                sim.turns += 1
                fact_prev_model, fact_prev_prompt = t["model"], p
            else:
                sim.prev_ts = t["timestamp"]
        con.close()
        per_session.append({"sid": sid[-8:], "turns": len(turns), "cost_fact": round(s_cost_f, 2), "cost_sim": round(s_cost_s, 2),
                            "rules": dict(s_rules)})
        totals["cost_fact"] += s_cost_f
        totals["cost_sim"] += s_cost_s
        done += len(turns)
        print(f"  {sid[-8:]} turns={len(turns):5} fact=${s_cost_f:8.2f} sim=${s_cost_s:8.2f}  [{done} turns, {time.time()-t0:.0f}s]", flush=True)

    n_ok = sum(model_turns_fact.values())
    pricey_fact = sum(v for m, v in model_turns_fact.items() if m in PRICEY)
    pricey_sim = sum(v for m, v in model_turns_sim.items() if m in PRICEY)
    summary = {
        "window_days": DAYS, "sessions": len(sessions), "turns": done, "ok_turns": n_ok,
        "priced_turns": totals["priced_turns"], "unpriced_by_model": dict(unpriced),
        "cost_fact_usd": round(totals["cost_fact"], 2), "cost_sim_usd": round(totals["cost_sim"], 2),
        "cost_delta_pct": round(100 * (totals["cost_sim"] - totals["cost_fact"]) / max(1e-9, totals["cost_fact"]), 1),
        "hypothetical_extra_work": {
            "cheaper_model_turns": totals["cheaper_model_turns"],
            "cheaper_model_sim_cost": round(totals["cheaper_model_sim_cost"], 2),
            "sim_cost_if_1.25x": round(totals["cost_sim"] + 0.25 * totals["cheaper_model_sim_cost"], 2),
            "sim_cost_if_1.5x": round(totals["cost_sim"] + 0.5 * totals["cheaper_model_sim_cost"], 2),
        },
        "uncertain_openai_cold": {"turns": uncertain_cold_turns, "cold_charge_usd": round(uncertain_cold_cost, 2),
                                   "note": "OpenAI measured warm at 25 min; 600 s is the spec floor. This is the cost the sim charged for 600-1500 s idles that may really have been warm."},
        "rules": dict(rules), "cold_reasons": dict(cold_reasons),
        "model_switches": {"fact": switch_fact, "sim": switch_sim},
        "effort_forks_sim": totals["effort_forks"],
        "effort_sim": dict(effort_sim),
        "pricey_share": {"fact": round(pricey_fact / max(1, n_ok), 3), "sim": round(pricey_sim / max(1, n_ok), 3)},
        "model_turns_fact": dict(model_turns_fact.most_common()),
        "model_turns_sim": dict(model_turns_sim.most_common()),
        "streak_position_hist": dict(sorted(streak_hist.items())),
        "b7": dict(b7_diff),
        "ttl": CACHE_TTL,
        "elapsed_s": round(time.time() - t0),
    }
    tag = os.environ.get("REPLAY_TAG", "full" if not SESSION_LIMIT else f"top{SESSION_LIMIT}")
    (OUT / f"summary-{tag}.json").write_text(json.dumps(summary, indent=2))
    (OUT / f"sessions-{tag}.json").write_text(json.dumps(per_session, indent=1))
    with (OUT / f"turns-{tag}.jsonl").open("w") as f:
        for r in turn_rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
