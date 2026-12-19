"""Fast, durable traffic totals independent of resettable quota counters."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone


async def report(conn, *, days: int = 30) -> dict:
    if days not in (0, 30, 90):
        raise ValueError("days must be 0 (all), 30, or 90")
    cursor = await conn.execute(
        "SELECT day, prompt_tokens, completion_tokens, requests "
        "FROM traffic_daily ORDER BY day"
    )
    rows = [dict(row) for row in await cursor.fetchall()]
    today = datetime.now(timezone.utc).date()
    first_day = rows[0]["day"] if rows else None
    start = (
        datetime.fromisoformat(first_day).date() if days == 0 and first_day
        else today - timedelta(days=(days or 1) - 1)
    )
    by_day = {row["day"]: row for row in rows}
    series = []
    day = start
    while day <= today:
        label = day.isoformat()
        row = by_day.get(label) or {}
        prompt = int(row.get("prompt_tokens") or 0)
        output = int(row.get("completion_tokens") or 0)
        series.append({
            "day": label,
            "prompt_tokens": prompt,
            "output_tokens": output,
            "total_tokens": prompt + output,
            "requests": int(row.get("requests") or 0),
        })
        day += timedelta(days=1)
    prompt_total = sum(int(row["prompt_tokens"]) for row in rows)
    output_total = sum(int(row["completion_tokens"]) for row in rows)
    return {
        "lifetime": {
            "prompt_tokens": prompt_total,
            "output_tokens": output_total,
            "total_tokens": prompt_total + output_total,
            "requests": sum(int(row["requests"]) for row in rows),
            "since": first_day,
        },
        "days": days,
        "series": series,
    }
