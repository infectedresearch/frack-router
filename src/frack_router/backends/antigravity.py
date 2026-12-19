"""Placeholder module for public API-key-only builds."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import Backend, BackendResult


def token_path() -> Path:
    return Path("data/unused-token.json")


class AntigravityAuth:
    def __init__(self, path: Path, client: Any = None):
        self.path = path
        self.last_error = None

    def has(self) -> bool:
        return False

    def snapshot(self) -> dict[str, Any]:
        return {"provider": "custom", "has_refresh": False}


class AntigravityBackend(Backend):
    def __init__(self, spec: Any, client: Any, auth: Any):
        self.spec = spec

    async def complete(self, model_upstream: str, payload: dict, **kwargs) -> BackendResult:
        raise NotImplementedError("Use the standard Gemini API key backend or a custom BYO adapter.")

    async def stream(self, model_upstream: str, payload: dict, **kwargs):
        raise NotImplementedError("Use the standard Gemini API key backend or a custom BYO adapter.")
        yield b""
