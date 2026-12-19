"""Upstreams must see exactly what a stock OpenCode client would send."""
from __future__ import annotations

import json

import httpx
from fastapi.testclient import TestClient

from frack_router.app import create_app
from frack_router.backends.anthropic import openai_to_anthropic
from frack_router.config import DEFAULT_USER_AGENT
from tests.conftest import make_settings

ADMIN = {"X-Admin-Token": "admin-secret"}
OC_UA = "opencode/1.18.30 ai-sdk/provider-utils/4.0.23 runtime/bun/1.3.14"
FRIEND_HEADERS = {
    "User-Agent": OC_UA,
    "x-session-id": "ses_abc",
    "x-session-affinity": "ses_abc",
}
# Exactly what OpenCode's generic openai-compatible provider sent us (captured 1.18.30).
OC_BODY = {
    "model": None,
    "max_tokens": 8000,
    "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
    "tools": [{"type": "function", "function": {"name": "bash", "description": "d", "parameters": {"type": "object"}}}],
    "tool_choice": "auto",
    "stream": True,
    "stream_options": {"include_usage": True},
}


def _run(tmp_path, model):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["headers"] = {k.lower(): v for k, v in request.headers.items()}
        captured["body"] = json.loads(request.content)
        captured["url"] = str(request.url)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=b"data: [DONE]\n\n")

    with TestClient(create_app(make_settings(tmp_path), transport=httpx.MockTransport(handler))) as client:
        raw = client.post("/admin/keys", headers=ADMIN, json={"label": "t"}).json()["key"]
        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {raw}", **FRIEND_HEADERS},
            json={**OC_BODY, "model": model},
        )
        assert resp.status_code == 200, resp.text
    return captured


def test_openrouter_looks_like_native_opencode_provider(tmp_path):
    cap = _run(tmp_path, "claude-sonnet-4")
    h = cap["headers"]
    assert h["user-agent"] == OC_UA
    assert h["x-session-id"] == "ses_abc" and h["x-session-affinity"] == "ses_abc"
    assert h["http-referer"] == "https://opencode.ai/" and h["x-title"] == "opencode"
    assert h["authorization"] == "Bearer test-or-key"
    assert "fracktron" not in json.dumps(h).lower()
    assert "python" not in h["user-agent"]
    b = cap["body"]
    # order + shape as @openrouter/ai-sdk-provider emits it
    assert list(b.keys()) == ["model", "max_tokens", "messages", "usage", "tools", "tool_choice", "stream"]
    assert b["usage"] == {"include": True}
    assert "stream_options" not in b
    assert b["messages"][0]["content"] == [{"type": "text", "text": "sys"}]
    assert b["model"] == "anthropic/claude-sonnet-4"


def test_openai_compat_looks_like_generic_opencode_provider(tmp_path):
    cap = _run(tmp_path, "qwen3.5-35b")
    h = cap["headers"]
    assert h["user-agent"] == OC_UA
    assert "http-referer" not in h and "x-title" not in h
    b = cap["body"]
    assert list(b.keys()) == ["model", "max_tokens", "messages", "tools", "tool_choice", "stream", "stream_options"]
    assert b["stream_options"] == {"include_usage": True}
    assert b["messages"][1]["content"] == "hi"


def test_non_opencode_client_gets_default_opencode_ua(tmp_path):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["ua"] = request.headers.get("user-agent")
        captured["sess"] = request.headers.get("x-session-id")
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "x"}}], "usage": {}})

    with TestClient(create_app(make_settings(tmp_path), transport=httpx.MockTransport(handler))) as client:
        raw = client.post("/admin/keys", headers=ADMIN, json={"label": "t"}).json()["key"]
        client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {raw}", "User-Agent": "curl/8.5"},
            json={"model": "qwen3.5-35b", "messages": [{"role": "user", "content": "hi"}]},
        )
    assert captured["ua"] == DEFAULT_USER_AGENT
    assert captured["sess"] is None


def test_anthropic_headers_and_shape_match_ai_sdk(tmp_path):
    cap = _run(tmp_path, "claude-direct")
    h = cap["headers"]
    assert h["user-agent"] == OC_UA
    assert h["anthropic-version"] == "2023-06-01"
    assert h["anthropic-beta"] == "interleaved-thinking-2025-05-14,fine-grained-tool-streaming-2025-05-14"
    assert h["x-api-key"] == "sk-ant-test"
    assert "authorization" not in h
    b = cap["body"]
    assert list(b.keys()) == ["model", "max_tokens", "system", "messages", "tools", "tool_choice", "stream"]
    assert b["system"] == [{"type": "text", "text": "sys"}]
    assert b["messages"][0]["content"] == [{"type": "text", "text": "hi"}]
    assert b["tools"][0] == {"name": "bash", "description": "d", "input_schema": {"type": "object"}}
    assert b["tool_choice"] == {"type": "auto"}


def test_anthropic_translation_without_tools_has_no_tool_choice():
    payload = openai_to_anthropic({"messages": [{"role": "user", "content": "x"}], "max_tokens": 5}, "m")
    assert "tool_choice" not in payload and "tools" not in payload
