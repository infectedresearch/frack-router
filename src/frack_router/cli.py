from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import uvicorn

from .config import load_settings
from .db import connect
from .episodes import evaluate_routing, list_episodes, rebuild_episodes
from .keys import (
    create_key,
    list_keys,
    reset_daily_usage,
    resolve_key,
    revoke,
    rotate_key,
    set_daily_token_cap,
)
from .migrate_captures import migrate_legacy_captures
from .oauth import OauthStore
from .store import get_rollout, list_rollouts


def _load_env_file() -> None:
    """Load data/admin.env (same file the systemd unit uses) for CLI runs."""
    from .config import ROOT

    path = ROOT / "data" / "admin.env"
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"'))


def main(argv: list[str] | None = None) -> int:
    _load_env_file()
    parser = argparse.ArgumentParser(prog="frack-router")
    sub = parser.add_subparsers(dest="cmd", required=True)

    serve = sub.add_parser("serve", help="run the OpenAI-compatible proxy")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)
    serve.add_argument("--quiet", action="store_true", help="suppress ASCII startup banner")

    stats = sub.add_parser("stats", help="terminal dashboard showing live savings, cache hits, and model mix")
    stats.add_argument("--days", type=float, default=7.0, help="rolling window in days (default: 7)")
    stats.add_argument("--watch", action="store_true", help="continuously refresh dashboard in place")
    stats.add_argument("--interval", type=float, default=2.0, help="refresh interval seconds for --watch")
    stats.add_argument("--demo", action="store_true", help="preview dashboard with sample trajectory telemetry")
    stats.add_argument("--no-color", action="store_true", help="disable ANSI colors")

    kc = sub.add_parser("key", help="manage API keys")
    ksub = kc.add_subparsers(dest="key_cmd", required=True)
    create = ksub.add_parser("create")
    create.add_argument("--label", required=True)
    create.add_argument("--admin", action="store_true")
    create.add_argument("--cap", type=int, default=0, help="daily token cap, 0=unlimited")
    ksub.add_parser("list")
    upd = ksub.add_parser("update")
    upd.add_argument("prefix")
    upd.add_argument("--cap", type=int, required=True, help="daily token cap, 0=unlimited/default")
    reset = ksub.add_parser("reset-usage")
    reset.add_argument("prefix")
    rot = ksub.add_parser("rotate")
    rot.add_argument("prefix")
    rev = ksub.add_parser("revoke")
    rev.add_argument("prefix")

    ro = sub.add_parser("rollout", help="inspect stored rollouts")
    rsub = ro.add_subparsers(dest="rollout_cmd", required=True)
    rlist = rsub.add_parser("list")
    rlist.add_argument("--limit", type=int, default=20)
    rshow = rsub.add_parser("show")
    rshow.add_argument("rid")

    episode = sub.add_parser("episode", help="assemble and inspect session episodes")
    esub = episode.add_subparsers(dest="episode_cmd", required=True)
    ebackfill = esub.add_parser("backfill")
    ebackfill.add_argument("--dry-run", action="store_true")
    ebackfill.add_argument("--session")
    elist = esub.add_parser("list")
    elist.add_argument("--limit", type=int, default=20)
    eeval = esub.add_parser("evaluate", help="preview Auto policy without inference calls")
    eeval.add_argument("--session")

    capture = sub.add_parser("capture", help="maintain lossless training captures")
    csub = capture.add_subparsers(dest="capture_cmd", required=True)
    cmigrate = csub.add_parser("migrate", help="compress legacy SQLite capture text")
    cmigrate.add_argument("--batch-size", type=int, default=25)
    cmigrate.add_argument("--max-batches", type=int)

    oauth = sub.add_parser("oauth", help="inspect OpenCode subscription credentials")
    osub = oauth.add_subparsers(dest="oauth_cmd", required=True)
    osub.add_parser("status")

    report = sub.add_parser(
        "report", help="what just happened: per-request routing, models and cost"
    )
    report.add_argument("--minutes", type=int, default=30)
    report.add_argument("--session", default=None, help="limit to one session id")

    rp = sub.add_parser(
        "replay", help="offline: what stored traffic would cost under auto (no API calls)"
    )
    rp.add_argument("--limit", type=int, default=None)
    rp.add_argument("--days", type=float, default=None)
    rp.add_argument("--json", action="store_true")
    rp.add_argument("--quality", action="store_true",
                    help="also show observational quality signals")

    dp = sub.add_parser(
        "decider-replay",
        help="offline: compare stored decider shadow tiers to the policy that ran",
    )
    dp.add_argument("--days", type=float, default=None)
    dp.add_argument("--json", action="store_true")

    audit = sub.add_parser(
        "audit", help="fail if real traffic shows token waste (run after deploying)"
    )
    audit.add_argument("--minutes", type=int, default=120)
    audit.add_argument("--min-cache-hit", type=float, default=50.0,
                       help="percent, over cacheable providers")
    audit.add_argument("--min-requests", type=int, default=5,
                       help="skip the cache check below this many large requests")
    audit.add_argument("--max-quota-age", type=int, default=3600,
                       help="fail if a metered provider's newest snapshot is older than this")

    policy = sub.add_parser(
        "policy-report", help="Auto policy v2 detectors over recent turns (exit 1 on an alert)"
    )
    policy.add_argument("--hours", type=float, default=6.0)
    policy.add_argument("--json", action="store_true")

    prepaid = sub.add_parser(
        "prepaid-backfill",
        help="fill prepaid spend from stored rollout costs (idempotent)",
    )
    prepaid.add_argument("--provider", default=None, help="quota provider, default: every budgeted backend")

    archive = sub.add_parser(
        "archive",
        help="move old rollouts into data/archive (kept; not deleted)",
    )
    archive.add_argument("--days", type=int, default=7,
                         help="move rollouts older than this many days")
    archive.add_argument("--limit", type=int, default=None,
                         help="stop after this many rows (for a first batch)")

    drift = sub.add_parser(
        "catalog-drift",
        help="probe new cheaper models and promote the ones that answer",
    )
    drift.add_argument("--no-notify", action="store_true")

    rollouts = sub.add_parser(
        "rollouts",
        help="seal/rotate the live concatenated-gzip rollouts capture",
    )
    rollouts_sub = rollouts.add_subparsers(dest="rollouts_cmd", required=True)
    rstatus = rollouts_sub.add_parser(
        "status", help="show live size / sealed sets / whether rotation is due"
    )
    rstatus.add_argument(
        "--size-threshold-bytes",
        type=int,
        default=None,
        help="override size threshold (default 8 GiB)",
    )
    rstatus.add_argument(
        "--max-age-seconds",
        type=int,
        default=None,
        help="override age threshold (default 14d)",
    )
    rrotate = rollouts_sub.add_parser(
        "rotate",
        help="cut live rollouts.jsonl.gz aside (requires writer stopped + empty outbox)",
    )
    rrotate.add_argument(
        "--force",
        action="store_true",
        help="rotate even when below size/age thresholds",
    )
    rrotate.add_argument(
        "--stamp",
        default=None,
        help="sealed directory stamp (default UTC YYYY-MM-DD)",
    )
    rrotate.add_argument(
        "--size-threshold-bytes",
        type=int,
        default=None,
    )
    rrotate.add_argument(
        "--max-age-seconds",
        type=int,
        default=None,
    )
    rrotate.add_argument(
        "--finalize",
        action="store_true",
        help="also verify+COMPLETE in-process (slow on multi-GB; prefer cut then finalize)",
    )
    rrotate.add_argument(
        "--allow-running-writer",
        action="store_true",
        help="dangerous: skip the external stopped-writer check (tests only)",
    )
    raccess = rollouts_sub.add_parser(
        "rotate-access",
        help="rename a drained access.jsonl (requires writer stopped + empty outbox)",
    )
    raccess.add_argument("--min-bytes", type=int, default=64 * 1024 * 1024)
    rfinal = rollouts_sub.add_parser(
        "finalize",
        help="verify a cut sealed dir and write MANIFEST+COMPLETE",
    )
    rfinal.add_argument("sealed_dir", help="path to sealed-rollouts/<stamp>/")

    args = parser.parse_args(argv)
    if args.cmd == "serve":
        return _serve(args)
    if args.cmd == "stats":
        return _stats_cmd(args)
    if args.cmd == "catalog-drift":
        return _catalog_drift(args)
    if args.cmd == "rollouts":
        return _rollouts_cmd(args)
    return asyncio.run(_async_cmd(args))


def _catalog_drift(args) -> int:
    import os
    from .catalog_drift import run
    from .config import load_settings
    settings = load_settings()
    token = os.environ.get("FRACK_ADMIN_TOKEN") or settings.admin_token
    if not token:
        print("catalog-drift: FRACK_ADMIN_TOKEN unset")
        return 1
    base = f"http://{settings.host}:{settings.port}"
    result = run(base, token, notify=not args.no_notify)
    print(
        f"catalog-drift: promoted={','.join(result['promoted']) or '-'} "
        f"held={','.join(result['held']) or '-'}"
    )
    return 0


def _stats_cmd(args) -> int:
    from .tui import render_stats_dashboard, watch_stats

    db_path: Path | None = None
    if not args.demo:
        try:
            db_path = load_settings().db_path
        except Exception:
            db_path = Path("data/frack.db")
    if args.watch:
        return watch_stats(db_path, days=args.days, interval=args.interval, demo=args.demo)
    color = False if args.no_color else None
    print(render_stats_dashboard(db_path, days=args.days, demo=args.demo, color=color))
    return 0


def _serve(args) -> int:
    settings = load_settings()
    host = args.host or settings.host
    port = args.port or settings.port
    if not getattr(args, "quiet", False):
        from .tui import render_serve_banner

        print(
            render_serve_banner(
                host,
                port,
                backends=sorted(settings.backends.keys()),
                models_count=len(settings.models),
                db_path=settings.db_path,
            )
        )
    # Keep graceful connection drain below systemd's TimeoutStopSec=20 so
    # ASGI lifespan shutdown (SQLite/outbox flush) always runs instead of SIGKILL.
    uvicorn.run(
        "frack_router.app:create_app",
        host=host,
        port=port,
        factory=True,
        reload=False,
        timeout_graceful_shutdown=15,
        timeout_keep_alive=5,
    )
    return 0


def _fmt(n: Any) -> str:
    try:
        return f"{int(n):,}"
    except (TypeError, ValueError):
        return "-"


async def _report(conn, args) -> int:
    """Answer 'what did that turn actually do' without reading raw SQL."""
    import time as _time

    since = _time.time() - max(1, args.minutes) * 60
    sql = (
        "SELECT timestamp,session_id,model,backend,requested_model,route_reason,"
        "route_tier,route_degraded,status,error,prompt_tokens,completion_tokens,"
        "cached_tokens,usage_json,route_attempts_json,wall_time_s "
        "FROM rollouts WHERE timestamp>=?"
    )
    params: list[Any] = [since]
    if args.session:
        sql += " AND session_id=?"
        params.append(args.session)
    cursor = await conn.execute(sql + " ORDER BY timestamp", params)
    rows = [dict(r) for r in await cursor.fetchall()]
    if not rows:
        print(f"No requests in the last {args.minutes} minutes.")
        return 0

    sessions: dict[str, list[dict]] = {}
    for row in rows:
        sessions.setdefault(row["session_id"] or "(no session)", []).append(row)

    totals = {"uncached": 0, "cache_read": 0, "cache_write": 0, "output": 0}
    print(f"{len(rows)} request(s) across {len(sessions)} session(s), last {args.minutes}m\n")
    for session, items in sessions.items():
        parent = None
        for item in items:
            attempts = json.loads(item["route_attempts_json"] or "[]")
            if attempts and attempts[0].get("parent_session_id"):
                parent = attempts[0]["parent_session_id"]
        header = f"session {session}"
        if parent:
            header += f"   (subagent of {parent})"
        print(header)
        print(f"  {'time':8} {'routed model':22} {'tier':10} {'why':26} "
              f"{'uncached':>9} {'cached':>9} {'out':>7}")
        for item in items:
            usage = json.loads(item["usage_json"] or "null") or {}
            details = usage.get("prompt_tokens_details") or {}
            cached = int(item["cached_tokens"] or details.get("cached_tokens") or 0)
            write = int(details.get("cache_creation_tokens") or 0)
            prompt = int(item["prompt_tokens"] or 0)
            uncached = max(0, prompt - cached - write)
            out = int(item["completion_tokens"] or 0)
            totals["uncached"] += uncached
            totals["cache_read"] += cached
            totals["cache_write"] += write
            totals["output"] += out
            when = datetime.fromtimestamp(item["timestamp"], timezone.utc).strftime("%H:%M:%S")
            trigger = ""
            attempts = json.loads(item["route_attempts_json"] or "[]")
            if attempts and attempts[0].get("trigger") == "tool_continuation":
                trigger = " (tool)"
            flags = []
            if item["route_degraded"]:
                flags.append("DEGRADED")
            if item["status"] and item["status"] >= 400:
                flags.append(f"HTTP {item['status']}")
            if item["error"]:
                flags.append(str(item["error"])[:40])
            asked = item["requested_model"] or ""
            routed = item["model"] or "?"
            label = routed if asked in ("", routed) else f"{routed}"
            print(f"  {when:8} {label:22} {(item['route_tier'] or '-'):10} "
                  f"{((item['route_reason'] or '-') + trigger):26} "
                  f"{_fmt(uncached):>9} {_fmt(cached):>9} {_fmt(out):>7}"
                  + (f"  [{', '.join(flags)}]" if flags else ""))
        print()

    by_model: dict[str, dict[str, int]] = {}
    for row in rows:
        usage = json.loads(row["usage_json"] or "null") or {}
        details = usage.get("prompt_tokens_details") or {}
        cached = int(row["cached_tokens"] or details.get("cached_tokens") or 0)
        write = int(details.get("cache_creation_tokens") or 0)
        entry = by_model.setdefault(row["model"] or "?", {"n": 0, "uncached": 0, "out": 0})
        entry["n"] += 1
        entry["uncached"] += max(0, int(row["prompt_tokens"] or 0) - cached - write)
        entry["out"] += int(row["completion_tokens"] or 0)
    print("per model (uncached input is what drives plan burn):")
    for model, entry in sorted(by_model.items(), key=lambda kv: -kv[1]["uncached"]):
        print(f"  {model:24} {entry['n']:>3} req   uncached {_fmt(entry['uncached']):>10}"
              f"   output {_fmt(entry['out']):>8}")
    hit = (totals["cache_read"] / (totals["cache_read"] + totals["uncached"] + totals["cache_write"])
           * 100) if (totals["cache_read"] + totals["uncached"] + totals["cache_write"]) else 0
    print(f"\ntotals: uncached {_fmt(totals['uncached'])}  cache-read {_fmt(totals['cache_read'])}"
          f"  cache-write {_fmt(totals['cache_write'])}  output {_fmt(totals['output'])}"
          f"  | cache hit {hit:.1f}%")
    return 0


def _fmt_pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}%"


async def _decider_replay_cmd(conn, args) -> int:
    import time as _time

    from .replay import decider_replay, load_decider_rows

    since = _time.time() - args.days * 86400 if args.days else None
    result = decider_replay(await load_decider_rows(conn, since=since))
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    overall = result["overall"]
    print(
        f"decider shadow replay over {result['eligible']:,} eligible episodes "
        f"(excluded {result['excluded_context_risk']:,} context_risk, "
        f"{result['unusable']:,} unusable; no API calls)\n"
    )
    print(
        f"  agree {_fmt_pct(overall['agree_pct'])}   "
        f"up {overall['up']:,}   down {overall['down']:,}"
    )
    print(
        f"  as routed      ${overall['actual_usd']:>10,.2f}   "
        f"({overall['priced']:,} priced)"
    )
    print(f"  decider tier   ${overall['decider_usd']:>10,.2f}")
    print(f"  delta          ${overall['delta_usd']:>10,.2f}")
    print(f"\n  {result['caveats']}\n")
    print(f"  {'group':24}{'n':>6}{'agree':>8}{'up':>6}{'down':>6}{'bad agree':>12}{'bad up':>10}")
    for name, group in result["groups"].items():
        print(
            f"  {name:24}{group['episodes']:>6}{_fmt_pct(group['agree_pct']):>8}"
            f"{group['up']:>6}{group['down']:>6}"
            f"{_fmt_pct(group['bad_pct_agree']):>12}{_fmt_pct(group['bad_pct_up']):>10}"
        )
    gate = result["phase3"]
    print(f"\nphase 3: {'ready for review' if gate['ready'] else 'not ready'}")
    for blocker in gate["blockers"]:
        print(f"  - {blocker}")
    print(f"  {gate['note']}")
    return 0


async def _replay_cmd(conn, args) -> int:
    import time as _time

    from .replay import load_rows, quality_signals, replay

    since = _time.time() - args.days * 86400 if args.days else None
    rows = await load_rows(conn, limit=args.limit, since=since)
    if not rows:
        print("replay: no priceable captures found")
        return 0
    result = replay(rows)
    if args.quality:
        result["quality"] = await quality_signals(conn)
    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    print(f"offline replay over {result['requests']:,} recorded requests "
          f"(no API calls, no quota)\n")
    print(f"  as routed      ${result['actual_usd']:>10,.2f}")
    print(f"  under auto     ${result['auto_usd']:>10,.2f}")
    print(f"  saved          ${result['saved_usd']:>10,.2f}   "
          f"({result['saved_pct']}% cheaper)")
    print(f"  rerouted       {result['rerouted']:,} of {result['requests']:,} "
          f"({result['rerouted_pct']}%)\n")
    print("  tier mix:   " + ", ".join(f"{k}={v}" for k, v in result["tiers"].items()))
    print("  reasons:    " + ", ".join(f"{k}={v}" for k, v in result["reasons"].items()))
    print(f"\n  {'model':24}{'req':>6}{'as routed':>12}{'under auto':>12}")
    for model, entry in result["per_model"].items():
        print(f"  {model:24}{entry['requests']:>6}{entry['actual_usd']:>12,.2f}"
              f"{entry['auto_usd']:>12,.2f}")
    if "quality" in result:
        print(f"\nquality signals ({result['quality']['note']}):")
        print(f"  {'model':24}{'episodes':>9}{'turns/ep':>10}{'fail+corr':>11}")
        for model, q in result["quality"]["models"].items():
            pct = q["fail_or_correction_pct"]
            print(f"  {model:24}{q['episodes']:>9}{q['avg_turns_per_episode']:>10}"
                  f"{(f'{pct}%' if pct is not None else '-'):>11}")
    print(f"\ncaveats: {result['caveats']}")
    return 0


async def _audit(conn, args, settings=None) -> int:
    """Check live captures for the waste patterns mocks cannot see.

    Unit tests prove the router *can* behave; this proves it *did*, against the
    provider's own reported usage. Exits non-zero so it can gate a deploy.
    """
    import time as _time

    since = _time.time() - max(1, args.minutes) * 60
    cursor = await conn.execute(
        "SELECT model,backend,session_id,status,error,prompt_tokens,completion_tokens,"
        "cached_tokens,usage_json,route_attempts_json,requested_model "
        "FROM rollouts WHERE timestamp>=? ORDER BY timestamp", (since,))
    rows = [dict(r) for r in await cursor.fetchall()]
    if not rows:
        print(f"audit: no traffic in the last {args.minutes}m; nothing to check")
        return 0

    failures: list[str] = []
    warnings: list[str] = []
    # Providers that bill cache reads at a discount; a miss here is real money.
    # Unmetered (local) backends never report cache fields, so they cannot fail
    # this floor — there is no plan to burn.
    cacheable = {"anthropic", "openai"}
    if settings is not None:
        cacheable = {
            name for name, spec in settings.backends.items()
            if spec.metered and name in cacheable
        }
    big_in = big_cached = big_n = 0
    per_model: dict[str, list[int]] = {}
    for row in rows:
        usage = json.loads(row["usage_json"] or "null") or {}
        details = usage.get("prompt_tokens_details") or {}
        cached = int(row["cached_tokens"] or details.get("cached_tokens") or 0)
        prompt = int(row["prompt_tokens"] or 0)
        attempts = json.loads(row["route_attempts_json"] or "[]")
        if len(attempts) > 2:
            failures.append(f"{row['model']} made {len(attempts)} upstream attempts")
        if row["backend"] in cacheable and prompt >= 20_000 and (row["status"] or 0) < 400:
            big_in += prompt
            big_cached += cached
            big_n += 1
            per_model.setdefault(row["model"], [0, 0])
            per_model[row["model"]][0] += prompt
            per_model[row["model"]][1] += cached

    if big_n >= args.min_requests:
        hit = 100.0 * big_cached / big_in if big_in else 0.0
        line = (f"cache hit {hit:.1f}% over {big_n} large requests "
                f"({big_cached:,} cached / {big_in:,} input)")
        if hit < args.min_cache_hit:
            failures.append(f"{line} — below the {args.min_cache_hit:.0f}% floor")
        else:
            print(f"audit: {line}")
        for model, (inp, cac) in sorted(per_model.items(), key=lambda kv: -kv[1][0]):
            pct = 100.0 * cac / inp if inp else 0.0
            flag = "  <== NO CACHING" if pct < 1 and inp > 100_000 else ""
            print(f"   {model:24} {pct:5.1f}%  input {inp:>10,}{flag}")
            if pct < 1 and inp > 100_000:
                failures.append(f"{model} cached nothing across {inp:,} input tokens")
    else:
        print(f"audit: only {big_n} large cacheable requests; cache check skipped")

    cursor = await conn.execute(
        "SELECT provider,window,utilization,observed_at,source FROM quota_snapshots WHERE id IN "
        "(SELECT MAX(id) FROM quota_snapshots GROUP BY provider,window)")
    newest: dict[str, float] = {}
    for row in await cursor.fetchall():
        stale_refusal = (
            row["source"] == "refusal"
            and row["observed_at"]
            and _time.time() - float(row["observed_at"]) >= 30 * 60
        )
        if row["utilization"] is not None and row["utilization"] >= 99 and not stale_refusal:
            warnings.append(f"{row['provider']}/{row['window']} is exhausted")
        if row["observed_at"]:
            newest[row["provider"]] = max(newest.get(row["provider"], 0), row["observed_at"])
    recent = await conn.execute(
        "SELECT DISTINCT backend FROM rollouts WHERE timestamp>=? AND status<400",
        (_time.time() - 3600,),
    )
    recent_metered = {
        row["backend"] for row in await recent.fetchall() if row["backend"] in cacheable
    }
    for backend in sorted(recent_metered):
        seen = newest.get(backend)
        if seen is None or _time.time() - seen > args.max_quota_age:
            age = "never" if seen is None else f"{int(_time.time() - seen)}s ago"
            failures.append(f"{backend} quota snapshot is stale ({age})")

    for message in warnings:
        print(f"audit: WARN  {message}")
    for message in failures:
        print(f"audit: FAIL  {message}")
    if failures:
        print(f"\naudit FAILED with {len(failures)} finding(s)")
        return 1
    print("\naudit passed")
    return 0


async def _prepaid_backfill(conn, settings, args) -> int:
    from .quota import QuotaTracker

    budgets = {
        name: spec.budget_usd
        for name, spec in settings.backends.items()
        if spec.budget_usd
    }
    tracker = QuotaTracker(conn, httpx.AsyncClient(), None, budgets=budgets)
    targets = [
        (name, spec.oauth_provider or name)
        for name, spec in settings.backends.items()
        if spec.budget_usd and (args.provider in (None, spec.oauth_provider or name))
    ]
    if not targets:
        print("prepaid-backfill: no budgeted backend matched")
        return 1
    for backend, provider in targets:
        result = await tracker.backfill_prepaid(backend, provider)
        print(
            f"prepaid-backfill: {provider} inserted={int(result['inserted'])} "
            f"skipped={int(result['skipped'])} spent_usd={result['spent_usd']:.6f}"
        )
    return 0


def _rollouts_cmd(args) -> int:
    from .rollouts_rotate import (
        DEFAULT_MAX_AGE_SECONDS,
        DEFAULT_SIZE_THRESHOLD_BYTES,
        cold_monthly_archives,
        cut_live_rollouts,
        finalize_sealed_rollouts,
        rotate_access_log,
        live_jsonl_path,
        pending_outbox_count,
        sealed_root,
        should_rotate,
    )

    settings = load_settings()
    data_dir = settings.data_dir
    if args.rollouts_cmd == "rotate-access":
        try:
            dest = rotate_access_log(
                data_dir, db_path=settings.db_path, min_bytes=args.min_bytes
            )
        except RuntimeError as exc:
            print(f"access rotate refused: {exc}", file=sys.stderr)
            return 2
        print("access rotate skipped" if dest is None else f"access rotated={dest}")
        return 0
    if args.rollouts_cmd == "finalize":
        result = finalize_sealed_rollouts(Path(args.sealed_dir))
        print(
            f"finalized: sealed={result.sealed_dir} bytes={result.source_bytes} "
            f"sha256={result.source_sha256} members={result.members}"
        )
        return 0
    size_threshold = (
        args.size_threshold_bytes
        if getattr(args, "size_threshold_bytes", None) is not None
        else DEFAULT_SIZE_THRESHOLD_BYTES
    )
    max_age = (
        args.max_age_seconds
        if getattr(args, "max_age_seconds", None) is not None
        else DEFAULT_MAX_AGE_SECONDS
    )
    live = live_jsonl_path(data_dir)
    live_size = live.stat().st_size if live.exists() else 0
    pending = pending_outbox_count(settings.db_path) if settings.db_path.exists() else 0
    due, reason = should_rotate(
        data_dir,
        size_threshold_bytes=size_threshold,
        max_age_seconds=max_age,
        force=bool(getattr(args, "force", False)),
    )
    if args.rollouts_cmd == "status":
        print(f"live={live} bytes={live_size}")
        print(f"pending_outbox={pending}")
        print(f"rotate_due={due} reason={reason}")
        root = sealed_root(data_dir)
        if root.is_dir():
            for child in sorted(root.iterdir()):
                if not child.is_dir():
                    continue
                complete = child / "COMPLETE"
                verified = child / ".CEPH_COMPLETE_VERIFIED"
                print(
                    f"sealed={child.name} complete={complete.is_file()} "
                    f"ceph_verified={verified.is_file()}"
                )
        cold = cold_monthly_archives(data_dir)
        for path in cold:
            print(f"cold_monthly_archive={path}")
        return 0
    if args.rollouts_cmd == "rotate":
        if not due:
            print(f"rotate skipped: {reason}")
            return 0
        if pending:
            print(f"refusing rotate: {pending} pending persistence_outbox rows", file=sys.stderr)
            return 2
        if not getattr(args, "allow_running_writer", False):
            try:
                import subprocess

                probe = subprocess.run(
                    ["systemctl", "is-active", "frack-router"],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if probe.stdout.strip() == "active":
                    print(
                        "refusing rotate while frack-router.service is active; "
                        "stop it first or use the rotate_frack_router_rollouts.sh orchestrator",
                        file=sys.stderr,
                    )
                    return 2
            except OSError:
                pass
        if args.finalize:
            from .rollouts_rotate import rotate_live_rollouts

            result = rotate_live_rollouts(
                data_dir,
                db_path=settings.db_path,
                stamp=args.stamp,
                finalize=True,
            )
            print(
                f"rotated: sealed={result.sealed_dir} bytes={result.source_bytes} "
                f"sha256={result.source_sha256} members={result.members}"
            )
            return 0
        result = cut_live_rollouts(
            data_dir,
            db_path=settings.db_path,
            stamp=args.stamp,
        )
        print(
            f"cut: sealed={result.sealed_dir} bytes={result.source_bytes} "
            f"(finalize separately before upload)"
        )
        return 0
    print(f"unknown rollouts command: {args.rollouts_cmd}", file=sys.stderr)
    return 2


async def _async_cmd(args) -> int:
    settings = load_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    conn = await connect(settings.db_path)
    try:
        if args.cmd == "report":
            return await _report(conn, args)
        if args.cmd == "audit":
            return await _audit(conn, args, settings)
        if args.cmd == "policy-report":
            from .policy_report import auto_policy_report
            report = await auto_policy_report(conn, hours=args.hours)
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                for k, v in report["metrics"].items():
                    print(f"{k:34} {v}")
                for alert in report["alerts"]:
                    print(f"ALERT: {alert}")
            return 0 if report["ok"] else 1
        if args.cmd == "replay":
            return await _replay_cmd(conn, args)
        if args.cmd == "decider-replay":
            return await _decider_replay_cmd(conn, args)
        if args.cmd == "prepaid-backfill":
            return await _prepaid_backfill(conn, settings, args)
        if args.cmd == "archive":
            from .archive import archive_older_than
            result = await archive_older_than(
                settings.db_path, days=args.days, limit=args.limit,
            )
            print(f"archive: moved {result['moved']} rollouts older than {args.days}d "
                  f"into {settings.data_dir / 'archive'}")
            print("hot rows removed only after the archive copy verified. jsonl captures untouched.")
            return 0
        if args.cmd == "key":
            if args.key_cmd == "create":
                raw, key = await create_key(
                    conn,
                    label=args.label,
                    is_admin=args.admin,
                    daily_token_cap=args.cap,
                )
                print(f"id={key.id} prefix={key.prefix} label={key.label}")
                print(raw)
                print("Store this key now; it is not shown again.", file=sys.stderr)
                return 0
            if args.key_cmd == "list":
                for key in await list_keys(conn):
                    state = "revoked" if key.revoked else "active"
                    admin = " admin" if key.is_admin else ""
                    print(
                        f"{key.id}\t{key.prefix}\t{state}{admin}\tcap={key.daily_token_cap}\t{key.label}"
                    )
                return 0
            if args.key_cmd == "update":
                key = await resolve_key(conn, args.prefix)
                if not key:
                    print("not found")
                    return 1
                key = await set_daily_token_cap(conn, key.id, args.cap)
                print(f"id={key.id} prefix={key.prefix} cap={key.daily_token_cap} {key.label}")
                return 0
            if args.key_cmd == "reset-usage":
                key = await resolve_key(conn, args.prefix)
                if not key or not await reset_daily_usage(conn, key.id):
                    print("not found")
                    return 1
                print(f"reset id={key.id} prefix={key.prefix} {key.label}")
                return 0
            if args.key_cmd == "rotate":
                key = await resolve_key(conn, args.prefix)
                if not key:
                    print("not found")
                    return 1
                rotated = await rotate_key(conn, key.id)
                if not rotated:
                    print("not found")
                    return 1
                raw, key = rotated
                print(f"id={key.id} prefix={key.prefix} label={key.label}")
                print(raw)
                print("Store this key now; it is not shown again.", file=sys.stderr)
                return 0
            if args.key_cmd == "revoke":
                ok = await revoke(conn, args.prefix)
                print("revoked" if ok else "not found")
                return 0 if ok else 1
        if args.cmd == "rollout":
            if args.rollout_cmd == "list":
                rows = await list_rollouts(conn, limit=args.limit)
                for row in rows:
                    print(
                        f"{row['rid']}\t{row['model']}\t{row['status']}\t"
                        f"{row['prompt_tokens']}/{row['completion_tokens']}\t"
                        f"{row['key_label']}\t{(row['error'] or '')[:60]}"
                    )
                return 0
            if args.rollout_cmd == "show":
                row = await get_rollout(conn, args.rid)
                if not row:
                    print("not found", file=sys.stderr)
                    return 1
                print(json.dumps(row, indent=2, default=str))
                return 0
        if args.cmd == "episode":
            if args.episode_cmd == "backfill":
                summary = await rebuild_episodes(
                    conn, session_id=args.session, dry_run=args.dry_run
                )
                print(json.dumps(summary, indent=2, sort_keys=True))
                return 0
        if args.cmd == "capture":
            if args.capture_cmd == "migrate":
                summary = await migrate_legacy_captures(
                    conn,
                    batch_size=args.batch_size,
                    max_batches=args.max_batches,
                )
                print(json.dumps(summary, indent=2, sort_keys=True))
                return 0
            if args.episode_cmd == "list":
                for row in await list_episodes(conn, limit=args.limit):
                    print(
                        f"{row['session_id']}\t{row['episode_index']}\t{row['label']}\t"
                        f"{row['requested_model']}->{row['routed_model']}\t"
                        f"{row['prompt_tokens']}/{row['completion_tokens']}\t"
                        f"{row['requests']} requests"
                    )
                return 0
            if args.episode_cmd == "evaluate":
                available = {model.id for model in settings.models if model.id != "auto"}
                summary = await evaluate_routing(
                    conn, available=available, session_id=args.session
                )
                print(json.dumps(summary, indent=2, sort_keys=True))
                return 0
        if args.cmd == "oauth":
            if not settings.oauth_file:
                print("auth.oauth_file is unset", file=sys.stderr)
                return 1
            if not settings.oauth_file.exists():
                print(f"oauth file missing: {settings.oauth_file}", file=sys.stderr)
                return 1
            async with httpx.AsyncClient() as client:
                rows = OauthStore(
                    settings.oauth_file, client, dict(settings.oauth_fallbacks)
                ).snapshot()
            if not rows:
                print("no oauth credentials")
                return 1
            for row in rows:
                refresh = "refresh=yes" if row["has_refresh"] else "refresh=no"
                print(f"{row['provider']}\texpires_in={row['expires_in_s']}s\t{refresh}")
            return 0
    finally:
        await conn.close()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
