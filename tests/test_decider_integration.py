from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import httpx
from fastapi.testclient import TestClient

from frack_router.app import create_app
from frack_router.config import ModelSpec
from frack_router.db import connect
from tests.conftest import make_settings

ADMIN = {"X-Admin-Token": "admin-secret"}


def _mint(client: TestClient) -> str:
    response = client.post("/admin/keys", headers=ADMIN, json={"label": "decider-test"})
    assert response.status_code == 200
    return response.json()["key"]


def test_auto_persists_decider_shadow_without_changing_route(tmp_path):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if request.url.path == "/decide":
            return httpx.Response(
                200,
                json={
                    "tier": {
                        "choice": "frontier",
                        "confidence": 0.88,
                        "type": "choice",
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": "qwen",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "done"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1},
            },
        )

    extra = (
        ModelSpec(
            id="qwen3.8-27b",
            name="Qwen coder",
            backend="vllm",
            upstream_id="Qwen/Qwen3.8-27B-FP8",
            context=65536,
            output=8192,
        ),
        ModelSpec(
            id="gpt-5.6-sol",
            name="Sol",
            backend="openai",
            upstream_id="gpt-5.6-sol",
            context=200000,
            output=8192,
        ),
        ModelSpec(
            id="auto",
            name="Auto",
            backend="openai",
            upstream_id="auto",
            context=200000,
            output=8192,
        ),
    )
    base = make_settings(tmp_path)
    settings = replace(
        base,
        models=base.models + extra,
        decider_url="http://decider",
    )
    with TestClient(create_app(settings, transport=httpx.MockTransport(handler))) as client:
        raw = _mint(client)
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {raw}", "x-session-id": "shadow-session"},
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "read foo"}],
            },
        )
        assert response.status_code == 200
        assert response.headers["x-frack-model"] == "qwen3.8-27b"

    async def load_row():
        conn = await connect(settings.db_path)
        try:
            cursor = await conn.execute(
                "SELECT route_tier,route_reason,decider_json FROM rollouts "
                "WHERE requested_model='auto'"
            )
            row = await cursor.fetchone()
            episode_cursor = await conn.execute(
                "SELECT route_reason,route_tier,decider_json FROM decider_episodes"
            )
            episode = await episode_cursor.fetchone()
            return row, episode
        finally:
            await conn.close()

    row, episode = asyncio.run(load_row())
    assert row[0] == "free"
    assert row[1] == "easy_read_prompt"
    shadow = json.loads(row[2])
    assert shadow["tier"] == "frontier"
    assert shadow["confidence"] == 0.88
    assert isinstance(shadow["latency_ms"], float)
    assert episode[0] == "easy_read_prompt"
    assert episode[1] == "free"
    assert json.loads(episode[2])["tier"] == "frontier"
    assert sum(url.endswith("/decide") for url in calls) == 1
