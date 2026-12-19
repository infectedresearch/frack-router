"""Placeholder module for public API-key-only builds."""
from __future__ import annotations

from typing import Any


def select_upstream(spec: Any, effort: str | None = None) -> str:
    return str(getattr(spec, "upstream_id", "") or "")


async def fetch_available(*args: Any, **kwargs: Any) -> list[Any]:
    return []


async def fetch_payload(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return {}
