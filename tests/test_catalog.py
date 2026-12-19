from __future__ import annotations

import json
import os

import httpx
import pytest
from fastapi.testclient import TestClient

from frack_router.app import create_app
from frack_router.catalog import (
    CatalogManager,
    get_model,
    list_openai_models,
    opencode_provider_block,
)
from frack_router.config import CatalogSpec
from tests.conftest import make_settings


def _model(name: str, **overrides) -> dict:
    model = {
        "id": "dynamic-model",
        "name": name,
        "tool_call": True,
        "modalities": {"input": ["text"], "output": ["text"]},
        "limit": {"context": 200000, "output": 64000},
    }
    model.update(overrides)
    return model


def _payload(**providers) -> dict:
    payload = {
        "anthropic": {"models": {}},
        "openai": {"models": {}},
        "xai": {"models": {}},
    }
    payload.update(providers)
    return payload


def _dynamic_settings(tmp_path, **catalog_changes):
    catalog = CatalogSpec(
        source_url="https://catalog.test/api.json",
        refresh_interval_seconds=3600,
        **catalog_changes,
    )
    return make_settings(tmp_path, catalog=catalog)


@pytest.mark.asyncio
async def test_aggregate_discovers_future_providers_and_survives_cache(tmp_path):
    ids = ["google/gemini-4-argon", "new-provider/new-model"]
    payload = {"openrouter": {"models": {mid: _model(mid, id=mid) for mid in ids}}}
    settings = _dynamic_settings(tmp_path, provider_backends=(("openrouter", "openrouter"),))
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))) as client:
        manager = CatalogManager(settings, client)
        assert await manager.refresh()
        for mid in ids:
            model = get_model(manager.snapshot, mid)
            assert model.upstream_id == mid
            assert model.backend == "openrouter"
        restored = CatalogManager(settings, client)
        assert restored.load_cache()
        assert get_model(restored.snapshot, ids[0]).upstream_id == ids[0]
        assert ids[0] in opencode_provider_block(settings, restored.snapshot)["provider"]["fracktron"]["models"]


@pytest.mark.asyncio
async def test_catalog(tmp_path):
    settings = make_settings(tmp_path)
    async with httpx.AsyncClient() as client:
        manager = CatalogManager(settings, client)
        spec = get_model(manager.snapshot, "claude-sonnet-4")
        assert spec.upstream_id == "anthropic/claude-sonnet-4"
        listing = list_openai_models(manager.snapshot)
        assert listing["data"][0]["id"] == "claude-sonnet-4"
        block = opencode_provider_block(settings, manager.snapshot)
        assert block["provider"]["fracktron"]["options"]["baseURL"].endswith("/v1")
        assert "claude-sonnet-4" in block["provider"]["fracktron"]["models"]


@pytest.mark.asyncio
async def test_refresh_includes_text_tool_models_and_filters_untrusted_entries(tmp_path):
    valid_gpt = _model(
        "GPT-5.6 Sol",
        id="gpt-5.6-sol",
        reasoning=True,
        reasoning_options=[{"type": "effort", "values": ["none", "low", "high", "max"]}],
    )
    valid_claude = _model(
        "Claude Opus 5",
        id="claude-opus-5",
        reasoning=True,
        reasoning_options=[{"type": "effort", "values": ["low", "medium", "high"]}],
    )
    payload = _payload(
        openai={
            "models": {
                "gpt-5.6-sol": valid_gpt,
                "no-tools": _model("No tools", id="no-tools", tool_call=False),
                "audio-only": _model(
                    "Audio only", id="audio-only", modalities={"output": ["audio"]}
                ),
                "bad/id": _model("Bad ID", id="bad/id"),
                "bad-limit": _model(
                    "Bad limit", id="bad-limit", limit={"context": -1, "output": 10}
                ),
            }
        },
        anthropic={"models": {"claude-opus-5": valid_claude}},
        malicious={"models": {"owned": _model("Owned", id="owned")}},
    )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
    ) as client:
        manager = CatalogManager(_dynamic_settings(tmp_path), client)
        assert await manager.refresh()

    ids = [model.id for model in manager.snapshot.models]
    assert ids[-2:] == ["claude-opus-5", "gpt-5.6-sol"]
    assert not {"no-tools", "audio-only", "bad/id", "bad-limit", "owned"} & set(ids)
    models = opencode_provider_block(manager.settings, manager.snapshot)["provider"]["fracktron"]["models"]
    assert models["gpt-5.6-sol"]["variants"]["max"] == {"reasoningEffort": "max"}
    assert models["claude-opus-5"]["variants"]["medium"] == {"effort": "medium"}
    assert models["gpt-5.6-sol"]["reasoning"] is True


@pytest.mark.asyncio
async def test_refresh_keeps_subscription_models_and_drops_codex_incompatible(tmp_path):
    payload = _payload(
        anthropic={
            "models": {
                "claude-opus-5": _model("Claude Opus 5", id="claude-opus-5"),
                "old-claude": _model("Old Claude", id="old-claude", status="deprecated"),
            }
        },
        openai={
            "models": {
                "gpt-5.6-sol": _model("GPT-5.6 Sol", id="gpt-5.6-sol"),
                "gpt-5.4": _model("GPT-5.4", id="gpt-5.4"),
                "gpt-5.4-mini": _model("GPT-5.4 Mini", id="gpt-5.4-mini"),
                "gpt-5.6": _model("GPT-5.6", id="gpt-5.6"),
                "gpt-4o": _model("GPT-4o", id="gpt-4o"),
                "gpt-5.5-pro": _model("GPT-5.5 Pro", id="gpt-5.5-pro"),
                "gpt-5.3-codex-spark": _model("Spark", id="gpt-5.3-codex-spark"),
            }
        },
        xai={"models": {"grok-4.6": _model("Grok 4.6", id="grok-4.6")}},
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
    ) as client:
        manager = CatalogManager(_dynamic_settings(tmp_path), client)
        assert await manager.refresh()
    ids = {model.id for model in manager.snapshot.models}
    assert {"claude-opus-5", "gpt-5.6-sol", "gpt-5.4", "grok-4.6"} <= ids
    assert not {"old-claude", "gpt-5.6", "gpt-4o", "gpt-5.5-pro", "gpt-5.3-codex-spark", "gpt-5.4-mini"} & ids
    assert get_model(manager.snapshot, "gpt-5.6-sol").backend == "openai"
    assert get_model(manager.snapshot, "claude-opus-5").backend == "anthropic"


@pytest.mark.asyncio
async def test_malformed_and_timeout_refresh_keep_current_snapshot(tmp_path):
    settings = _dynamic_settings(tmp_path)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"openai": []}))
    ) as client:
        manager = CatalogManager(settings, client)
        before = manager.snapshot
        assert not await manager.refresh()
        assert manager.snapshot is before

    def timeout(_: httpx.Request):
        raise httpx.ReadTimeout("secret-token-must-not-leak")

    async with httpx.AsyncClient(transport=httpx.MockTransport(timeout)) as client:
        manager = CatalogManager(settings, client)
        before = manager.snapshot
        assert not await manager.refresh()
        assert manager.snapshot is before
        assert manager.status()["last_error"] == "network: request timed out"


@pytest.mark.asyncio
async def test_atomic_last_good_cache_reload_survives_failed_network(tmp_path):
    payload = _payload(
        openai={
            "models": {
                "gpt-5.6-sol": _model(
                    "GPT-5.6 Sol",
                    id="gpt-5.6-sol",
                    reasoning=True,
                    reasoning_options=[{"type": "effort", "values": ["low", "high"]}],
                )
            }
        }
    )
    settings = _dynamic_settings(tmp_path)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
    ) as client:
        writer = CatalogManager(settings, client)
        assert await writer.refresh()
    cache = settings.data_dir / settings.catalog.cache_filename
    assert cache.exists()
    assert not list(settings.data_dir.glob(".*.tmp"))

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(503))
    ) as client:
        reader = CatalogManager(settings, client)
        assert reader.load_cache()
        cached_snapshot = reader.snapshot
        assert not await reader.refresh()
        assert reader.snapshot is cached_snapshot
        assert get_model(reader.snapshot, "gpt-5.6-sol").upstream_id == "gpt-5.6-sol"
        assert dict(get_model(reader.snapshot, "gpt-5.6-sol").variants) == {
            "low": {"reasoningEffort": "low"},
            "high": {"reasoningEffort": "high"},
        }


@pytest.mark.asyncio
async def test_cache_write_failure_does_not_publish_unpersisted_snapshot(tmp_path, monkeypatch):
    payload = _payload(openai={"models": {"new-model": _model("New", id="new-model")}})
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
    ) as client:
        manager = CatalogManager(_dynamic_settings(tmp_path), client)
        before = manager.snapshot

        def fail_replace(source, destination):
            raise OSError("disk unavailable")

        monkeypatch.setattr(os, "replace", fail_replace)
        assert not await manager.refresh()
        assert manager.snapshot is before
        assert "new-model" not in manager.snapshot.by_id
        assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.asyncio
async def test_static_collision_takes_precedence(tmp_path):
    payload = _payload(
        openai={
            "models": {
                "claude-sonnet-4": _model("Network impostor", id="claude-sonnet-4")
            }
        }
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
    ) as client:
        manager = CatalogManager(_dynamic_settings(tmp_path), client)
        assert await manager.refresh()
    model = get_model(manager.snapshot, "claude-sonnet-4")
    assert model.name == "Claude Sonnet 4"
    assert model.backend == "openrouter"


def test_live_snapshot_is_shared_by_endpoints_router_key_validation_and_admin_refresh(tmp_path):
    calls = 0
    upstream_model = None

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls, upstream_model
        if request.url.host == "catalog.test":
            calls += 1
            model_id = "dynamic-one" if calls == 1 else "dynamic-two"
            return httpx.Response(
                200,
                json=_payload(
                    openai={"models": {model_id: _model(model_id, id=model_id)}}
                ),
            )
        upstream_model = json.loads(request.content)["model"]
        return httpx.Response(
            200,
            json={
                "id": "response-1",
                "object": "chat.completion",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    settings = _dynamic_settings(tmp_path)
    with TestClient(create_app(settings, transport=httpx.MockTransport(handler))) as client:
        raw = client.post(
            "/admin/keys",
            headers={"X-Admin-Token": "admin-secret"},
            json={"label": "dynamic", "models": ["dynamic-one"]},
        ).json()["key"]
        auth = {"Authorization": f"Bearer {raw}"}
        assert [m["id"] for m in client.get("/v1/models", headers=auth).json()["data"]] == [
            "dynamic-one"
        ]
        assert set(client.get("/v1/opencode-config", headers=auth).json()["provider"]["fracktron"]["models"]) == {
            "dynamic-one"
        }
        well_known = client.get("/.well-known/opencode")
        assert "dynamic-one" in well_known.json()["config"]["provider"]["fracktron"]["models"]
        assert well_known.headers["cache-control"] == "no-cache"
        assert client.get("/.well-known/opencode", headers={"If-None-Match": well_known.headers["etag"]}).status_code == 304
        response = client.post(
            "/v1/chat/completions",
            headers=auth,
            json={"model": "dynamic-one", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert response.status_code == 200
        assert upstream_model == "dynamic-one"
        assert client.post("/admin/catalog/refresh").status_code == 401
        refreshed = client.post(
            "/admin/catalog/refresh", headers={"X-Admin-Token": "admin-secret"}
        )
        assert refreshed.status_code == 200
        assert refreshed.json()["refreshed"] is True
        assert "dynamic-two" in {
            m["id"]
            for m in client.get(
                "/v1/models",
                headers={
                    "Authorization": "Bearer "
                    + client.post(
                        "/admin/keys",
                        headers={"X-Admin-Token": "admin-secret"},
                        json={"label": "all"},
                    ).json()["key"]
                },
            ).json()["data"]
        }
        health = client.get(
            "/admin/health", headers={"X-Admin-Token": "admin-secret"}
        ).json()["catalog"]
        assert health["network_state"] == "success"
        assert health["model_count"] == len(settings.models) + 1
