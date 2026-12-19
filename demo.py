#!/usr/bin/env python3
"""Zero-API-key 2-second offline demo of Trajectory Routing vs. Per-Turn Routers.

Replays a realistic 80-turn, 120k-token coding-agent session with intermittent tool
failures under empirically measured 95% warm prefix-cache economics (0.1x read vs
1.0x cold prefill on model switch). Run with:

    uv run python demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from frack_router.auto_route import AUTO_POLICY_VERSION, choose_universal, verify_escalate_threshold


def turn_cost(in_rate: float, out_rate: float, pt: int, out_tok: int, warm: bool) -> float:
    if warm:
        in_cost = (pt * 0.05 * in_rate + pt * 0.95 * in_rate * 0.10) / 1e6
    else:
        in_cost = (pt * in_rate) / 1e6
    return in_cost + (out_tok * out_rate) / 1e6


def main() -> int:
    print(f"frack-router Trajectory Routing Demo ({AUTO_POLICY_VERSION})")
    print("=" * 66)

    # 1. Live policy routing examples (zero API keys needed)
    available = {"qwen3.8-27b", "gpt-6-luna", "gpt-6.1-sol", "claude-sonnet-5", "claude-opus-5-5", "gpt-6-astra"}
    cases = [
        ("Stateless title/commit offload", [{"role": "user", "content": "Generate a concise title for this conversation in 4 words."}], None, 600, {}),
        ("Expiring-soon quota cold start", [{"role": "user", "content": "Refactor retry backoff in client.py"}], None, 1200, {"claude-sonnet-5": 45.0}),
        ("Warm-cache sticky retention", [{"role": "user", "content": "Fix the failing import"}], "gpt-6.1-sol", 85_000, {"claude-sonnet-5": 90.0}),
    ]
    print("\n1) Live Policy Decisions (real auto_route.choose_universal):")
    for label, msgs, sticky, pt, exp in cases:
        d = choose_universal(
            msgs,
            available=available,
            sticky=sticky,
            prompt_tokens=pt,
            utilization={m: 10.0 for m in available},
            rate_of={"qwen3.8-27b": 0.0, "gpt-6-luna": 0.1, "gpt-6.1-sol": 2.0, "claude-sonnet-5": 2.0, "claude-opus-5-5": 4.0, "gpt-6-astra": 10.0},
            expiry_bonus=exp,
        )
        print(f"   - {label:32s} -> {d.model:16s} (reason={d.reason})")

    print(f"   - B9 escalation threshold: <90k={verify_escalate_threshold(50_000)} failures | >=90k={verify_escalate_threshold(95_000)} failures")

    # 2. 80-turn 120k-token coding session cost comparison
    turns, pt, out_tok = 80, 120_000, 350
    fail_turns = {10, 22, 35, 48, 49, 50, 65}  # 1-off hiccups + one real 3-failure streak at 48-50
    frontier = turn_cost(10, 50, pt, out_tok, False) + (turns - 1) * turn_cost(10, 50, pt, out_tok, True)

    # Per-turn semantic router switches to frontier on every failure turn and back next turn
    per_turn = turn_cost(2, 10, pt, out_tok, False)
    prev = "workhorse"
    pt_switches = 0
    for i in range(1, turns):
        cur = "frontier" if i in fail_turns else "workhorse"
        warm = cur == prev
        if not warm:
            pt_switches += 1
        ir, or_ = (10, 50) if cur == "frontier" else (2, 10)
        per_turn += turn_cost(ir, or_, pt, out_tok, warm)
        prev = cur

    # Jump-on-first-failure captures the session on frontier from turn 10 onward
    jump = turn_cost(2, 10, pt, out_tok, False) + 9 * turn_cost(2, 10, pt, out_tok, True)
    jump += turn_cost(10, 50, pt, out_tok, False) + (turns - 11) * turn_cost(10, 50, pt, out_tok, True)

    # frack-router stays warm on workhorse through 1-off hiccups, escalates to strong ($4/$20) at turn 50 (streak=3), releases after 6 clean turns
    frack = turn_cost(2, 10, pt, out_tok, False)
    prev = "workhorse"
    fr_switches = 0
    for i in range(1, turns):
        cur = "strong" if 50 <= i <= 56 else "workhorse"
        warm = cur == prev
        if not warm:
            fr_switches += 1
        ir, or_ = (4, 20) if cur == "strong" else (2, 10)
        frack += turn_cost(ir, or_, pt, out_tok, warm)
        prev = cur

    print("\n2) 80-Turn, 120k-Token Coding Session (1-off hiccups + one 3-failure streak):")
    print(f"   Pinned Frontier ($10/$50)      : ${frontier:6.2f}  (baseline)")
    print(f"   Jump-on-First-Failure (capture): ${jump:6.2f}  (-{(1 - jump / frontier) * 100:4.1f}% vs frontier)")
    print(f"   Per-Turn Semantic Router       : ${per_turn:6.2f}  (-{(1 - per_turn / frontier) * 100:4.1f}% vs frontier · {pt_switches} switches)")
    print(f"   frack-router Trajectory Policy : ${frack:6.2f}  (-{(1 - frack / frontier) * 100:4.1f}% vs frontier · -{(1 - frack / per_turn) * 100:4.1f}% vs per-turn · {fr_switches} switches)")
    print("\nFull paper & interactive simulator: https://fracktron.com/research/trajectory-routing/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
