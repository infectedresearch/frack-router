"""BYO-adapter plugin interface for custom inference backends.

Configure a custom backend in `config.toml`:

    [backends.my_gateway]
    type = "custom"
    base_url = "https://my-gateway.internal/v1"
    api_key_env = "MY_GATEWAY_API_KEY"
    flavor = "my_pkg.my_adapter:MyCustomBackend"

The referenced callable/class is invoked as `factory(spec, client)` and must
return a `Backend` implementation (see `frack_router.backends.base.Backend`).
"""
from __future__ import annotations

import importlib
from typing import Any, Callable

import httpx

from .backends.base import Backend
from .config import BackendSpec

_REGISTRY: dict[str, Callable[[BackendSpec, httpx.AsyncClient], Backend]] = {}


def register_adapter(name: str, factory: Callable[[BackendSpec, httpx.AsyncClient], Backend]) -> None:
    """Register an in-process custom backend factory by name."""
    if not name or not callable(factory):
        raise ValueError("adapter name must be non-empty and factory must be callable")
    _REGISTRY[name] = factory


def load_adapter(
    ref: str,
    spec: BackendSpec,
    client: httpx.AsyncClient,
) -> Backend:
    """Resolve a registered adapter name or `module.path:Callable` reference."""
    key = (ref or "").strip()
    if not key:
        raise ValueError(f"custom backend {spec.name!r} requires `flavor = \"module:Factory\"`")
    if key in _REGISTRY:
        return _REGISTRY[key](spec, client)
    if ":" not in key:
        raise ValueError(f"unknown adapter {key!r}; expected registered name or `module:Factory`")
    module_name, attr_name = key.split(":", 1)
    mod = importlib.import_module(module_name)
    factory: Any = getattr(mod, attr_name, None)
    if not callable(factory):
        raise TypeError(f"adapter {key!r} is not callable")
    return factory(spec, client)
