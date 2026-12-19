from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from frack_router.db import SCHEMA
from frack_router.tui import render_serve_banner, render_stats_dashboard


def test_render_serve_banner_and_demo_dashboard():
    banner = render_serve_banner(
        "127.0.0.1",
        8110,
        backends=["openai", "anthropic", "local_vllm"],
        models_count=6,
        color=False,
    )
    assert "ONLINE" in banner
    assert "http://127.0.0.1:8110/v1" in banner
    assert "frack-router stats --watch" in banner

    dash = render_stats_dashboard(demo=True, color=False)
    assert "ESTIMATED SAVINGS" in dash
    assert "PREFIX CACHE HIT RATE" in dash
    assert "MODEL MIX" in dash
    assert "gpt-6.1-sol" in dash


def test_render_stats_dashboard_from_sqlite(tmp_path: Path):
    db_path = tmp_path / "frack.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)
    now = time.time()
    conn.execute(
        """
        INSERT INTO rollouts (
            rid, timestamp, model, status, prompt_tokens, completion_tokens,
            cached_tokens, wall_time_s, request_json, session_id, route_reason
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("r1", now - 10, "gpt-6.1-sol", 200, 100_000, 500, 95_000, 2.1, "{}", "s1", "sticky_cache"),
    )
    conn.execute(
        """
        INSERT INTO rollouts (
            rid, timestamp, model, status, prompt_tokens, completion_tokens,
            cached_tokens, wall_time_s, request_json, session_id, route_reason
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("r2", now - 5, "qwen3.8-27b", 200, 1_200, 100, 0, 0.4, "{}", "s1", "auxiliary_offload"),
    )
    conn.commit()
    conn.close()

    dash = render_stats_dashboard(db_path, days=7.0, color=False)
    assert "ESTIMATED SAVINGS" in dash
    assert "gpt-6.1-sol" in dash
    assert "qwen3.8-27b" in dash
    assert "$0.00 (local)" in dash
    assert "2 turns across 1 sessions" in dash
