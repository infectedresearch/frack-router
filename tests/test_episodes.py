from __future__ import annotations

import json

from frack_router.db import connect
from frack_router.episodes import (
    assemble_episode_rows,
    evaluate_routing,
    rebuild_episodes,
    refresh_auto_policy_preview,
)


def _rollout(
    rid: int,
    messages: list[dict],
    *,
    status: int = 200,
    prompt: int = 10,
    completion: int = 2,
) -> dict:
    return {
        "id": rid,
        "timestamp": float(rid),
        "key_id": 1,
        "model": "gpt-5.6-sol",
        "requested_model": "auto",
        "status": status,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "session_id": "session-1",
        "request_json": json.dumps({"messages": messages}),
    }


def test_assembler_uses_latest_current_episode_result():
    first = [{"role": "user", "content": "fix tests"}]
    failed = first + [
        {"role": "assistant", "tool_calls": [{"function": {"name": "test"}}]},
        {"role": "tool", "content": "2 failed"},
    ]
    passed = failed + [
        {"role": "assistant", "tool_calls": [{"function": {"name": "test"}}]},
        {"role": "tool", "content": "12 passed in 1.0s"},
    ]
    rows = assemble_episode_rows([_rollout(1, first), _rollout(2, failed), _rollout(3, passed)])
    assert len(rows) == 1
    assert rows[0]["label"] == "pass"
    assert rows[0]["requests"] == 3
    assert rows[0]["prompt_tokens"] == 30


def test_assembler_applies_correction_to_previous_episode():
    first = [
        {"role": "user", "content": "change the API"},
        {"role": "assistant", "content": "finished"},
    ]
    corrected = first + [{"role": "user", "content": "No, that is not what I asked"}]
    rows = assemble_episode_rows([_rollout(1, first), _rollout(2, corrected)])
    assert [row["episode_index"] for row in rows] == [1, 2]
    assert rows[0]["label"] == "correction"
    assert rows[1]["label"] == "unlabeled"


async def test_rebuild_episodes_replaces_derived_rows(tmp_path):
    conn = await connect(tmp_path / "frack.db")
    try:
        messages = [
            {"role": "user", "content": "run tests"},
            {"role": "assistant", "tool_calls": [{"function": {"name": "test"}}]},
            {"role": "tool", "content": "4 passed"},
        ]
        await conn.execute(
            "INSERT INTO rollouts (rid, timestamp, key_id, model, requested_model, stream, "
            "status, prompt_tokens, completion_tokens, request_json, session_id) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            ("r1", 1.0, 1, "qwen3.8-27b", "auto", 0, 200, 20, 5, json.dumps({"messages": messages}), "s1"),
        )
        await conn.commit()
        dry = await rebuild_episodes(conn, dry_run=True)
        assert dry == {
            "dry_run": True,
            "rollouts": 1,
            "sessions": 1,
            "episodes": 1,
            "labels": {"pass": 1},
        }
        assert not await (await conn.execute("SELECT 1 FROM episodes")).fetchone()
        written = await rebuild_episodes(conn)
        assert written["dry_run"] is False
        row = await (await conn.execute("SELECT * FROM episodes")).fetchone()
        assert row["requested_model"] == "auto"
        assert row["routed_model"] == "qwen3.8-27b"
        assert row["label"] == "pass"
    finally:
        await conn.close()


async def test_evaluator_is_local_and_reports_policy_routes(tmp_path):
    conn = await connect(tmp_path / "frack.db")
    try:
        messages = [{"role": "user", "content": "Find where Widget is defined"}]
        await conn.execute(
            "INSERT INTO rollouts (rid, timestamp, key_id, model, stream, status, "
            "prompt_tokens, completion_tokens, request_json, session_id) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("r1", 1.0, 1, "gpt-5.6-sol", 0, 200, 20, 5, json.dumps({"messages": messages}), "s1"),
        )
        await conn.commit()
        result = await evaluate_routing(
            conn, available={"gpt-5.6-sol", "qwen3.8-27b"}
        )
        assert result["inference_requests"] == 0
        assert result["episodes"] == 1
        assert result["routes"][0]["model"] == "qwen3.8-27b"
    finally:
        await conn.close()


async def test_policy_preview_refresh_is_incremental_and_invalidates(monkeypatch, tmp_path):
    conn = await connect(tmp_path / "frack.db")
    available = {"gpt-5.6-sol", "qwen3.8-27b"}
    try:
        messages = [{"role": "user", "content": "find Widget"}]
        await conn.execute(
            "INSERT INTO rollouts (rid,timestamp,key_id,model,stream,status,request_json,session_id) "
            "VALUES (?,?,?,?,?,?,?,?)",
            ("r1", 1.0, 1, "gpt-5.6-sol", 0, 200, json.dumps({"messages": messages}), "s1"),
        )
        await conn.execute(
            "INSERT INTO episodes (session_id,episode_index,label) VALUES (?,?,?)",
            ("s1", 1, "pass"),
        )
        await conn.commit()

        first = await refresh_auto_policy_preview(conn, available=available)
        assert first["refresh_mode"] == "full"
        assert first["processed_rollouts"] == 1
        assert first["routes"][0]["model"] == "qwen3.8-27b"
        second = await refresh_auto_policy_preview(conn, available=available)
        assert second["refresh_mode"] == "incremental"
        assert second["processed_rollouts"] == 0

        await conn.execute(
            "INSERT INTO rollouts (rid,timestamp,key_id,model,stream,status,request_json,session_id) "
            "VALUES (?,?,?,?,?,?,?,?)",
            ("r2", 2.0, 1, "gpt-5.6-sol", 0, 200, json.dumps({"messages": messages}), "s2"),
        )
        await conn.execute(
            "INSERT INTO episodes (session_id,episode_index,label) VALUES (?,?,?)",
            ("s2", 1, "fail"),
        )
        await conn.commit()
        third = await refresh_auto_policy_preview(conn, available=available)
        assert third["refresh_mode"] == "incremental"
        assert third["processed_rollouts"] == 1
        assert third["episodes"] == 2

        await conn.execute(
            "UPDATE episodes SET label='correction' WHERE session_id='s1' AND episode_index=1"
        )
        await conn.commit()
        changed = await refresh_auto_policy_preview(conn, available=available)
        assert changed["processed_rollouts"] == 0
        assert changed["labels"] == {"correction": 1, "fail": 1}

        monkeypatch.setattr("frack_router.episodes.AUTO_POLICY_VERSION", "test-policy-v2")
        rebuilt = await refresh_auto_policy_preview(conn, available=available)
        assert rebuilt["refresh_mode"] == "full"
        assert rebuilt["processed_rollouts"] == 2
    finally:
        await conn.close()
