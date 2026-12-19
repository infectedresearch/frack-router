from __future__ import annotations

import os
from dataclasses import replace

os.environ.setdefault("FRACK_PROMOTIONS", "off")
from pathlib import Path

import httpx
import pytest

from frack_router.config import BackendSpec, CatalogSpec, ModelSpec, Settings


def make_settings(tmp_path: Path, **kwargs) -> Settings:
    backends = {
        "openrouter": BackendSpec(
            name="openrouter",
            type="openai_compat",
            base_url="https://openrouter.ai/api/v1",
            api_key_env="OPENROUTER_API_KEY",
            api_key="test-or-key",
            flavor="openrouter",
        ),
        "vllm": BackendSpec(
            name="vllm",
            type="openai_compat",
            base_url="http://127.0.0.1:8000/v1",
            api_key_env="VLLM_API_KEY",
            api_key="vllm",
        ),
        "anthropic": BackendSpec(
            name="anthropic",
            type="anthropic",
            base_url="https://api.anthropic.com",
            api_key_env="ANTHROPIC_API_KEY",
            api_key="sk-ant-test",
        ),
        "openai": BackendSpec(
            name="openai",
            type="openai_compat",
            base_url="https://api.openai.com/v1",
            api_key_env="OPENAI_API_KEY",
            api_key="sk-test",
        ),
    }
    models = (
        ModelSpec(
            id="claude-sonnet-4",
            name="Claude Sonnet 4",
            backend="openrouter",
            upstream_id="anthropic/claude-sonnet-4",
            context=200000,
            output=64000,
        ),
        ModelSpec(
            id="qwen3.5-35b",
            name="Qwen 3.5 35B (lab)",
            backend="vllm",
            upstream_id="QuantTrio/Qwen3.5-35B-A3B-AWQ",
            context=24576,
            output=8192,
        ),
        ModelSpec(
            id="claude-direct",
            name="Claude direct",
            backend="anthropic",
            upstream_id="claude-sonnet-4-20250514",
            context=200000,
            output=64000,
        ),
    )
    settings = Settings(
        host="127.0.0.1",
        port=8110,
        public_base_url="http://127.0.0.1:8110/v1",
        data_dir=tmp_path,
        admin_token="admin-secret",
        requests_per_minute=60,
        default_daily_token_cap=0,
        global_daily_token_cap=0,
        max_body_bytes=64 * 1024,
        backends=backends,
        models=models,
        catalog=CatalogSpec(source_url=""),
    )
    return replace(settings, **kwargs) if kwargs else settings


def json_handler(handler):
    def inner(request: httpx.Request) -> httpx.Response:
        return handler(request)

    return httpx.MockTransport(inner)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)
