"""Minimal API-key-mode OAuth placeholder for public frack-router builds.

Public releases use standard API keys (`api_key_env`), local GPUs (vLLM/Ollama),
or custom BYO backend adapters (`frack_router.adapters`).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


class OauthError(RuntimeError):
    pass


@dataclass
class OauthToken:
    provider: str
    access: str
    refresh: str = ""
    expires: int = 0
    account_id: str = ""
    extra_headers: tuple[tuple[str, str], ...] = ()


def chatgpt_account_id(access: str, stored: str | None = None) -> str:
    return stored or ""


class OauthStore:
    def __init__(self, path: Path | None = None, client: Any = None, fallbacks: Any = None, identity: Any = None):
        self.path = path
        self.client = client
        self.fallbacks = {}

    def has(self, provider: str) -> bool:
        return False

    def snapshot(self) -> list[dict[str, Any]]:
        return []

    async def access_token(self, provider: str) -> OauthToken:
        raise OauthError(f"OAuth is disabled in API-key mode for {provider}; configure api_key_env or a BYO adapter.")
