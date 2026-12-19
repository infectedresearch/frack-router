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
from frack_router.tui import COMPACT_LOGO, _Palette, _bar, use_color


def turn_cost(in_rate: float, out_rate: float, pt: int, out_tok: int, warm: bool) -> float:
    if warm:
        in_cost = (pt * 0.05 * in_rate + pt * 0.95 * in_rate * 0.10) / 1e6
    else:
        in_cost = (pt * in_rate) / 1e6
    return in_cost + (out_tok * out_rate) / 1e6


def main() -> int:
    p = _Palette(use_color())
    print()
    print(p.bright_green(COMPACT_LOGO))
    print(p.dim(f"  Trajectory Routing Offline Demo · Policy {AUTO_POLICY_VERSION} · Zero API Keys Needed"))
    print(p.border("  ════════════════════════════════════════════════════════════════════════════"))

    # 1. Live policy routing examples (zero API keys needed)
    available = {"qwen3.8-27b", "gpt-6-luna", "gpt-6.1-sol", "claude-sonnet-5", "claude-opus-5-5", "gpt-6-astra"}
    cases = [
        ("Stateless title/commit offload", [{"role": "user", "content": "Generate a concise title for this conversation in 4 words."}], None, 600, {}),
        ("Expiring-soon quota cold start", [{"role": "user", "content": "Refactor retry backoff in client.py"}], None, 1200, {"claude-sonnet-5": 45.0}),
        ("Warm-cache sticky retention", [{"role": "user", "content": "Fix the failing import"}], "gpt-6.1-sol", 85_000, {"claude-sonnet-5": 90.0}),
    ]
    print(f"\n  {p.bold('1) LIVE POLICY DECISIONS')} {p.dim('(real auto_route.choose_universal)')}")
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
        print(f"     {p.green('▸')} {label:32s} → {p.bright_cyan(f'{d.model:16s}')} {p.dim(f'(reason={d.reason})')}")

    print(
        f"     {p.green('▸')} {'B9 escalation threshold':32s} → "
        f"{p.cyan(f'<90k={verify_escalate_threshold(50_000)} failures')} {p.dim('|')} "
        f"{p.amber(f'>=90k={verify_escalate_threshold(95_000)} failures')}"
    )

    # 2. 80-turn 120k-token coding session cost comparison
    turns, pt, out_tok = 80, 120_000, 350
    fail_turns = {10, 22, 35, 48, 49, 50, 65}  # 1-off hiccups + one real 3-failure streak at 48-50
    frontier = turn_cost(10, 50, pt, out_tok, False) + (turns - 1) * turn_cost(10, 50, pt, out_tok, True)

    per_turn = turn_cost(2, 10, pt, out_tok, False)
    prev = "workhorse"
    pt_switches = 0
    for i in range(1, turns):
        cur = "frontier" if i in fail_turns else "workhorse"
        warm = cur == prev
        if not warm:
            pt_switches += 1
        per_turn += turn_cost(10 if cur == "frontier" else 2, 50 if cur == "frontier" else 10, pt, out_tok, warm)
        prev = cur

    jump_first = turn_cost(2, 10, pt, out_tok, False)
    prev = "workhorse"
    for i in range(1, turns):
        cur = "frontier" if i >= min(fail_turns) else "workhorse"
        jump_first += turn_cost(10 if cur == "frontier" else 2, 50 if cur == "frontier" else 10, pt, out_tok, cur == prev)
        prev = cur

    frack = turn_cost(2, 10, pt, out_tok, False)
    prev = "workhorse"
    streak = 0
    fr_switches = 0
    for i in range(1, turns):
        streak = streak + 1 if i in fail_turns else 0
        if streak >= 3:
            cur = "frontier"
        elif prev == "frontier" and i == 52:
            cur = "workhorse"
        else:
            cur = prev
        warm = cur == prev
        if not warm:
            fr_switches += 1
        frack += turn_cost(10 if cur == "frontier" else 2, 50 if cur == "frontier" else 10, pt, out_tok, warm)
        prev = cur

    print(f"\n  {p.bold('2) 80-TURN, 120K-TOKEN CODING SESSION')} {p.dim('(1-off hiccups + one 3-failure streak)')}")
    rows = [
        ("Pinned Frontier ($10/$50)", frontier, p.pink, "baseline"),
        ("Jump-on-First-Fail", jump_first, p.amber, f"{(jump_first - frontier) / frontier * 100:+.1f}% vs frontier"),
        ("Per-Turn Semantic Router", per_turn, p.cyan, f"{(per_turn - frontier) / frontier * 100:+.1f}% · {pt_switches} switches"),
        ("frack-router (Trajectory)", frack, p.bright_green, f"{(frack - frontier) / frontier * 100:+.1f}% · {(frack - per_turn) / per_turn * 100:+.1f}% vs per-turn · {fr_switches} switches"),
    ]
    for label, cost, color_fn, note in rows:
        bar = color_fn(_bar(cost / frontier, 22))
        print(f"     {label:26s} {bar}  {p.bold(f'${cost:5.2f}')}  {p.dim(note)}")

    print(f"\n  {p.dim('Terminal savings dashboard preview:')} {p.bright_green('uv run frack-router stats --demo')}")
    print(f"  {p.dim('Full paper & interactive simulator:')} {p.cyan('https://fracktron.com/research/trajectory-routing/')}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
