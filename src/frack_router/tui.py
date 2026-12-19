"""Zero-dependency FrackLabs terminal UX: ASCII art banner & live savings dashboard."""
from __future__ import annotations

import os
import sqlite3
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .auto_route import AUTO_POLICY_VERSION

# Default frontier reference rates ($ per 1M tokens: input, cached_input, output)
_FRONTIER_IN = 10.0
_FRONTIER_CACHED = 1.0
_FRONTIER_OUT = 50.0

# Fallback per-model rates when a model isn't in model_metadata
_DEFAULT_RATES: dict[str, tuple[float, float, float]] = {
    "qwen": (0.0, 0.0, 0.0),
    "llama": (0.0, 0.0, 0.0),
    "deepseek": (0.27, 0.07, 1.10),
    "mini": (0.25, 0.025, 2.00),
    "nano": (0.10, 0.01, 0.40),
    "luna": (0.10, 0.01, 0.40),
    "haiku": (0.80, 0.08, 4.00),
    "flash": (0.15, 0.0375, 0.60),
    "sonnet": (3.00, 0.30, 15.00),
    "sol": (2.00, 0.20, 10.00),
    "gpt-5": (2.00, 0.20, 10.00),
    "gpt-4o": (2.50, 0.625, 10.00),
    "opus": (15.00, 1.50, 75.00),
    "astra": (10.00, 1.00, 50.00),
}

ASCII_LOGO = r"""
  ███████╗██████╗  █████╗  ██████╗██╗  ██╗    ██████╗  ██████╗ ██╗   ██╗████████╗███████╗██████╗
  ██╔════╝██╔══██╗██╔══██╗██╔════╝██║ ██╔╝    ██╔══██╗██╔═══██╗██║   ██║╚══██╔══╝██╔════╝██╔══██╗
  █████╗  ██████╔╝███████║██║     █████╔╝     ██████╔╝██║   ██║██║   ██║   ██║   █████╗  ██████╔╝
  ██╔══╝  ██╔══██╗██╔══██║██║     ██╔═██╗     ██╔══██╗██║   ██║██║   ██║   ██║   ██╔══╝  ██╔══██╗
  ██║     ██║  ██║██║  ██║╚██████╗██║  ██╗    ██║  ██║╚██████╔╝╚██████╔╝   ██║   ███████╗██║  ██║
  ╚═╝     ╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝╚═╝  ╚═╝    ╚═╝  ╚═╝ ╚═════╝  ╚═════╝    ╚═╝   ╚══════╝╚═╝  ╚═╝
""".strip("\n")

COMPACT_LOGO = r"""
  ╔═╗╦═╗╔═╗╔═╗╦╔═   ╦═╗╔═╗╦ ╦╔╦╗╔═╗╦═╗
  ╠╣ ╠╦╝╠═╣║  ╠╩╗───╠╦╝║ ║║ ║ ║ ║╣ ╠╦╝
  ╚  ╩╚═╩ ╩╚═╝╩ ╩   ╩╚═╚═╝╚═╝ ╩ ╚═╝╩╚═
""".strip("\n")


class _Palette:
    def __init__(self, enabled: bool):
        self.enabled = enabled

    def _c(self, code: str, text: str) -> str:
        if not self.enabled:
            return text
        return f"\033[{code}m{text}\033[0m"

    def green(self, t: str) -> str:
        return self._c("38;5;84", t)

    def bright_green(self, t: str) -> str:
        return self._c("1;38;5;84", t)

    def cyan(self, t: str) -> str:
        return self._c("38;5;81", t)

    def bright_cyan(self, t: str) -> str:
        return self._c("1;38;5;81", t)

    def amber(self, t: str) -> str:
        return self._c("38;5;215", t)

    def pink(self, t: str) -> str:
        return self._c("38;5;204", t)

    def dim(self, t: str) -> str:
        return self._c("38;5;244", t)

    def bold(self, t: str) -> str:
        return self._c("1;97", t)

    def border(self, t: str) -> str:
        return self._c("38;5;29", t)


def use_color(explicit: bool | None = None) -> bool:
    if explicit is not None:
        return explicit
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return sys.stdout.isatty()


def _rates_for(model: str) -> tuple[float, float, float]:
    m = (model or "").lower()
    for needle, rates in _DEFAULT_RATES.items():
        if needle in m:
            return rates
    return (2.0, 0.2, 10.0)


def _turn_cost(model: str, prompt_tok: int, cached_tok: int, out_tok: int) -> float:
    in_r, cache_r, out_r = _rates_for(model)
    uncached = max(0, prompt_tok - cached_tok)
    return (uncached * in_r + cached_tok * cache_r + out_tok * out_r) / 1_000_000.0


def _frontier_cost(prompt_tok: int, cached_tok: int, out_tok: int) -> float:
    uncached = max(0, prompt_tok - cached_tok)
    return (uncached * _FRONTIER_IN + cached_tok * _FRONTIER_CACHED + out_tok * _FRONTIER_OUT) / 1_000_000.0


def _fmt_tokens(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


def _bar(ratio: float, width: int = 24, *, filled: str = "█", empty: str = "░") -> str:
    clamped = max(0.0, min(1.0, ratio))
    n = int(round(clamped * width))
    return (filled * n) + (empty * (width - n))


@dataclass
class RouterStats:
    window_label: str
    requests: int
    sessions: int
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    actual_cost: float
    frontier_cost: float
    cache_savings: float
    models: list[tuple[str, int, float]]  # (model, turns, actual_cost)
    reasons: list[tuple[str, int]]
    recent: list[dict[str, Any]]

    @property
    def saved_dollars(self) -> float:
        return max(0.0, self.frontier_cost - self.actual_cost)

    @property
    def saved_pct(self) -> float:
        if self.frontier_cost <= 0:
            return 0.0
        return (self.saved_dollars / self.frontier_cost) * 100.0

    @property
    def cache_hit_pct(self) -> float:
        if self.prompt_tokens <= 0:
            return 0.0
        return (self.cached_tokens / self.prompt_tokens) * 100.0


def demo_stats() -> RouterStats:
    """Realistic offline telemetry snapshot for `frack-router stats --demo`."""
    now = time.time()
    return RouterStats(
        window_label="DEMO · 7-DAY TRAJECTORY SNAPSHOT",
        requests=1_428,
        sessions=34,
        prompt_tokens=94_620_000,
        cached_tokens=89_980_000,
        completion_tokens=498_000,
        actual_cost=41.82,
        frontier_cost=198.45,
        cache_savings=161.96,
        models=[
            ("gpt-6.1-sol", 742, 18.90),
            ("claude-sonnet-5", 318, 12.14),
            ("qwen3.8-27b (local)", 246, 0.00),
            ("gpt-6-astra", 122, 10.78),
        ],
        reasons=[
            ("sticky_cache_warm", 982),
            ("auxiliary_offload", 246),
            ("turn0_workhorse", 138),
            ("verify_escalate_b9", 62),
        ],
        recent=[
            {"ts": now - 9, "model": "gpt-6.1-sol", "reason": "sticky_cache_warm", "pt": 84_200, "ct": 80_100, "lat": 2.4, "cost": 0.029},
            {"ts": now - 24, "model": "qwen3.8-27b", "reason": "auxiliary_offload", "pt": 1_120, "ct": 0, "lat": 0.6, "cost": 0.000},
            {"ts": now - 48, "model": "claude-sonnet-5", "reason": "sticky_cache_warm", "pt": 112_500, "ct": 107_800, "lat": 3.1, "cost": 0.052},
            {"ts": now - 95, "model": "gpt-6-astra", "reason": "verify_escalate_b9", "pt": 96_400, "ct": 91_000, "lat": 5.8, "cost": 0.168},
            {"ts": now - 140, "model": "gpt-6.1-sol", "reason": "turn0_workhorse", "pt": 4_800, "ct": 0, "lat": 1.3, "cost": 0.014},
            {"ts": now - 210, "model": "qwen3.8-27b", "reason": "auxiliary_offload", "pt": 890, "ct": 0, "lat": 0.5, "cost": 0.000},
        ],
    )


def load_stats(db_path: Path, *, days: float = 7.0) -> RouterStats:
    """Query local SQLite rollout history (read-only) for live terminal stats."""
    label = f"LAST {int(days)}D" if days == int(days) else f"LAST {days:.1f}D"
    if not db_path.is_file():
        return RouterStats(label, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, [], [], [])

    cutoff = time.time() - (days * 86400.0)
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2.0)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT timestamp, model, route_reason, session_id,
                   COALESCE(prompt_tokens, 0) AS pt,
                   COALESCE(cached_tokens, 0) AS ct,
                   COALESCE(completion_tokens, 0) AS out_tok,
                   COALESCE(wall_time_s, 0.0) AS lat
            FROM rollouts
            WHERE timestamp >= ? AND COALESCE(status, 200) < 400
            ORDER BY timestamp DESC
            """,
            (cutoff,),
        ).fetchall()
    except sqlite3.Error:
        return RouterStats(label, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, [], [], [])
    finally:
        conn.close()

    total_pt = 0
    total_ct = 0
    total_out = 0
    actual_cost = 0.0
    frontier_cost = 0.0
    cache_savings = 0.0
    sessions: set[str] = set()
    model_agg: dict[str, list[float]] = {}
    reason_agg: dict[str, int] = {}
    recent: list[dict[str, Any]] = []

    for row in rows:
        model = str(row["model"] or "unknown")
        reason = str(row["route_reason"] or "direct")
        pt = int(row["pt"] or 0)
        ct = min(pt, int(row["ct"] or 0))
        out_tok = int(row["out_tok"] or 0)
        lat = float(row["lat"] or 0.0)
        sid = row["session_id"]
        if sid:
            sessions.add(str(sid))

        cost = _turn_cost(model, pt, ct, out_tok)
        fcost = _frontier_cost(pt, ct, out_tok)
        in_r, cache_r, _ = _rates_for(model)
        cache_savings += (ct * max(0.0, in_r - cache_r)) / 1_000_000.0

        total_pt += pt
        total_ct += ct
        total_out += out_tok
        actual_cost += cost
        frontier_cost += fcost

        m_entry = model_agg.setdefault(model, [0.0, 0.0])
        m_entry[0] += 1.0
        m_entry[1] += cost
        reason_agg[reason] = reason_agg.get(reason, 0) + 1

        if len(recent) < 6:
            recent.append(
                {
                    "ts": float(row["timestamp"]),
                    "model": model,
                    "reason": reason,
                    "pt": pt,
                    "ct": ct,
                    "lat": lat,
                    "cost": cost,
                }
            )

    top_models = sorted(
        [(m, int(v[0]), v[1]) for m, v in model_agg.items()],
        key=lambda x: x[1],
        reverse=True,
    )[:5]
    top_reasons = sorted(reason_agg.items(), key=lambda x: x[1], reverse=True)[:4]

    return RouterStats(
        window_label=label,
        requests=len(rows),
        sessions=len(sessions),
        prompt_tokens=total_pt,
        cached_tokens=total_ct,
        completion_tokens=total_out,
        actual_cost=actual_cost,
        frontier_cost=frontier_cost,
        cache_savings=cache_savings,
        models=top_models,
        reasons=top_reasons,
        recent=recent,
    )


def render_serve_banner(
    host: str,
    port: int,
    *,
    backends: list[str] | None = None,
    models_count: int = 0,
    db_path: Path | None = None,
    color: bool | None = None,
) -> str:
    """Crisp ASCII art startup banner shown when launching `frack-router serve`."""
    p = _Palette(use_color(color))
    stats = load_stats(db_path, days=30.0) if db_path else None
    backend_str = ", ".join(backends or ["none configured"])
    url = f"http://{host}:{port}/v1"

    lines = [
        "",
        p.bright_green(COMPACT_LOGO),
        p.dim(f"  Cache-First Trajectory Router · Policy {AUTO_POLICY_VERSION} · Infected Research / FrackLabs"),
        p.border("  ╭──────────────────────────────────────────────────────────────────────────╮"),
        f"  {p.border('│')} {p.bright_green('● ONLINE')}   {p.bold('Endpoint:')} {p.bright_cyan(url):<42} {p.border('│')}",
        f"  {p.border('│')} {p.dim('Backends:')}  {backend_str[:46]:<46} {p.dim(f'({models_count} models)'):>14} {p.border('│')}",
    ]
    if stats and stats.requests > 0:
        saved_str = f"${stats.saved_dollars:,.2f} saved ({stats.saved_pct:.1f}% vs frontier)"
        cache_str = f"{stats.cache_hit_pct:.1f}% cache hit · {stats.requests:,} turns (30d)"
        lines.append(p.border("  ├──────────────────────────────────────────────────────────────────────────┤"))
        lines.append(f"  {p.border('│')} {p.bright_green('★ SAVINGS')}  {p.green(saved_str):<60} {p.border('│')}")
        lines.append(f"  {p.border('│')} {p.cyan('⚡ CACHE')}   {cache_str:<60} {p.border('│')}")
    else:
        lines.append(p.border("  ├──────────────────────────────────────────────────────────────────────────┤"))
        lines.append(
            f"  {p.border('│')} {p.dim('Ready for agent traffic. Point OPENAI_BASE_URL at the endpoint above.')}  {p.border('│')}"
        )
    lines.extend(
        [
            p.border("  ╰──────────────────────────────────────────────────────────────────────────╯"),
            p.dim("  Tip: run `frack-router stats --watch` in another terminal for live savings & cache telemetry."),
            "",
        ]
    )
    return "\n".join(lines)


def render_stats_dashboard(
    db_path: Path | None = None,
    *,
    days: float = 7.0,
    demo: bool = False,
    color: bool | None = None,
) -> str:
    """Render the full terminal savings & trajectory routing dashboard."""
    p = _Palette(use_color(color))
    s = demo_stats() if demo else load_stats(db_path or Path("data/frack.db"), days=days)
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = [
        p.bright_green(COMPACT_LOGO),
        f"  {p.dim('TRAJECTORY ROUTING TELEMETRY')}  {p.border('│')}  {p.cyan(s.window_label)}  {p.border('│')}  {p.dim(now_str)}",
        p.border("  ┌────────────────────────────────────────────────────────────────────────────┐"),
    ]

    if s.requests == 0:
        lines.extend(
            [
                f"  {p.border('│')}  {p.amber('No completed rollouts found in this window yet.')}                         {p.border('│')}",
                f"  {p.border('│')}  {p.dim('Start the router (`frack-router serve`) or preview with `--demo`.')}       {p.border('│')}",
                p.border("  └────────────────────────────────────────────────────────────────────────────┘"),
            ]
        )
        return "\n".join(lines)

    # Hero Savings + Cache Panel
    save_bar = p.green(_bar(s.saved_pct / 100.0, 26))
    cache_bar = p.cyan(_bar(s.cache_hit_pct / 100.0, 26))

    lines.extend(
        [
            f"  {p.border('│')}  {p.bold('ESTIMATED SAVINGS')}       {p.bright_green(f'${s.saved_dollars:,.2f}')}  {p.green(f'(-{s.saved_pct:.1f}% vs pinned frontier)')}",
            f"  {p.border('│')}  {save_bar}   {p.dim(f'Actual ${s.actual_cost:,.2f}  vs  Frontier ${s.frontier_cost:,.2f}')}",
            f"  {p.border('│')}",
            f"  {p.border('│')}  {p.bold('PREFIX CACHE HIT RATE')}   {p.bright_cyan(f'{s.cache_hit_pct:.1f}%')}  {p.dim(f'({_fmt_tokens(s.cached_tokens)} cached / {_fmt_tokens(s.prompt_tokens)} prompt · ${s.cache_savings:,.2f} cache credit)')}",
            f"  {p.border('│')}  {cache_bar}   {p.dim(f'{s.requests:,} turns across {s.sessions:,} sessions · {_fmt_tokens(s.completion_tokens)} out')}",
            p.border("  ├────────────────────────────────────────────────────────────────────────────┤"),
            f"  {p.border('│')}  {p.bold('MODEL MIX')}  {p.dim('(turns · share · estimated spend)')}",
        ]
    )

    max_turns = max((m[1] for m in s.models), default=1)
    for model, turns, mcost in s.models:
        share = (turns / s.requests) * 100.0
        bar = p.green(_bar(turns / max_turns, 18))
        cost_txt = p.bright_green("$0.00 (local)") if mcost == 0.0 else f"${mcost:,.2f}"
        lines.append(
            f"  {p.border('│')}  {model[:22]:<22} {bar} {turns:>5} ({share:>4.1f}%)  {cost_txt}"
        )

    if s.reasons:
        reason_chips = "  ".join(f"{p.cyan(r)}:{p.bold(str(c))}" for r, c in s.reasons)
        lines.extend(
            [
                p.border("  ├────────────────────────────────────────────────────────────────────────────┤"),
                f"  {p.border('│')}  {p.bold('POLICY DECISIONS')}  {reason_chips}",
            ]
        )

    if s.recent:
        lines.extend(
            [
                p.border("  ├────────────────────────────────────────────────────────────────────────────┤"),
                f"  {p.border('│')}  {p.bold('RECENT TURNS')}  {p.dim('(time · model · reason · cache% · latency · cost)')}",
            ]
        )
        for item in s.recent:
            tstr = datetime.fromtimestamp(item["ts"], tz=timezone.utc).strftime("%H:%M:%S")
            hit = (item["ct"] / item["pt"] * 100.0) if item["pt"] > 0 else 0.0
            hit_str = p.cyan(f"{hit:>4.0f}%") if hit >= 50 else p.dim(f"{hit:>4.0f}%")
            cost_s = p.green("$0.000") if item["cost"] == 0 else f"${item['cost']:.3f}"
            lines.append(
                f"  {p.border('│')}  {p.dim(tstr)}  {item['model'][:16]:<16} {item['reason'][:18]:<18} {hit_str}  {item['lat']:>4.1f}s  {cost_s}"
            )

    lines.append(p.border("  └────────────────────────────────────────────────────────────────────────────┘"))
    return "\n".join(lines)


def watch_stats(
    db_path: Path | None = None,
    *,
    days: float = 7.0,
    interval: float = 2.0,
    demo: bool = False,
) -> int:
    """Live-refreshing terminal dashboard (`frack-router stats --watch`)."""
    try:
        while True:
            if sys.stdout.isatty():
                sys.stdout.write("\033[2J\033[H")
            sys.stdout.write(render_stats_dashboard(db_path, days=days, demo=demo))
            sys.stdout.write(f"\n  Refreshing every {interval:.0f}s · Press Ctrl+C to exit.\n")
            sys.stdout.flush()
            time.sleep(interval)
    except KeyboardInterrupt:
        print()
        return 0
