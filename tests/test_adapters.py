from __future__ import annotations

import httpx
import pytest

from frack_router.adapters import load_adapter, register_adapter
from frack_router.backends.base import Backend, BackendResult
from frack_router.config import BackendSpec


class _DummyBackend(Backend):
    def __init__(self, spec: BackendSpec, client: httpx.AsyncClient):
        self.spec = spec
        self.client = client

    async def complete(self, model_upstream: str, payload: dict, **kwargs) -> BackendResult:
        return BackendResult(status=200, body={"ok": True})

    async def stream(self, model_upstream: str, payload: dict, **kwargs):
        yield b""


def test_byo_adapter_register_and_load():
    register_adapter("dummy_test_adapter", _DummyBackend)
    spec = BackendSpec(
        name="custom1", type="custom", base_url="http://localhost:9999",
        api_key_env="", flavor="dummy_test_adapter",
    )
    client = httpx.AsyncClient()
    backend = load_adapter("dummy_test_adapter", spec, client)
    assert isinstance(backend, _DummyBackend)
    assert backend.spec.name == "custom1"


def test_byo_adapter_module_colon_callable():
    spec = BackendSpec(
        name="custom2",
        type="custom",
        base_url="http://localhost:9999",
        api_key_env="",
        flavor="tests.test_adapters:_DummyBackend",
    )
    backend = load_adapter(spec.flavor, spec, httpx.AsyncClient())
    assert isinstance(backend, _DummyBackend)


def test_byo_adapter_rejects_missing_or_invalid_ref():
    spec = BackendSpec(name="bad", type="custom", base_url="http://localhost:9999", api_key_env="", flavor="")
    with pytest.raises(ValueError):
        load_adapter("", spec, httpx.AsyncClient())
    with pytest.raises(ValueError):
        load_adapter("nonexistent_no_colon", spec, httpx.AsyncClient())
