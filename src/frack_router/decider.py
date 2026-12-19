from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx

from .auto_route import UNIVERSAL_TIERS

log = logging.getLogger("frack_router.decider")

_TIER_NAMES: tuple[str, ...] = tuple(name for name, _ in UNIVERSAL_TIERS)
_QUESTION = "tier"
_STATE_CHARS = 2_000
_DEFAULT_TIMEOUT_S = 0.8
_CACHE_LIMIT = 10_000


@dataclass(frozen=True, slots=True)
class DeciderVerdict:
    tier: str
    confidence: float
    latency_ms: float

    def to_json(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "confidence": round(self.confidence, 4),
            "latency_ms": round(self.latency_ms, 1),
        }


class DeciderClient:
    def __init__(
        self,
        base_url: str,
        client: httpx.AsyncClient,
        *,
        timeout_s: float = _DEFAULT_TIMEOUT_S,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.client = client
        self.timeout_s = timeout_s
        self._cache: dict[tuple[str, int], DeciderVerdict | None] = {}
        self._inflight: dict[
            tuple[str, int], asyncio.Task[DeciderVerdict | None]
        ] = {}

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    async def tier_for_episode(
        self, session_key: str, episode_index: int, opening_text: str
    ) -> DeciderVerdict | None:
        cache_key = (session_key, episode_index)
        if cache_key in self._cache:
            return self._cache[cache_key]
        task = self._inflight.get(cache_key)
        if task is None:
            task = asyncio.create_task(self._ask(opening_text))
            self._inflight[cache_key] = task
        try:
            verdict = await task
        finally:
            self._inflight.pop(cache_key, None)
        self._cache[cache_key] = verdict
        if len(self._cache) > _CACHE_LIMIT:
            self._cache.pop(next(iter(self._cache)))
        return verdict

    async def _ask(self, opening_text: str) -> DeciderVerdict | None:
        state = (opening_text or "").strip()
        if not state:
            return None
        state = state[:_STATE_CHARS]
        body = {
            "context": state,
            "schema": {_QUESTION: {"type": "choice", "options": list(_TIER_NAMES)}},
        }
        started = time.monotonic()
        try:
            response = await asyncio.wait_for(
                self.client.post(
                    self.base_url + "/decide", json=body, timeout=self.timeout_s
                ),
                timeout=self.timeout_s,
            )
        except (TimeoutError, httpx.HTTPError, OSError) as exc:
            log.debug("decider unreachable: %s", exc)
            return None
        latency_ms = (time.monotonic() - started) * 1000
        if response.status_code != 200:
            log.debug("decider HTTP %s", response.status_code)
            return None
        try:
            payload = response.json()
        except ValueError:
            return None
        answer = payload.get(_QUESTION) if isinstance(payload, dict) else None
        if not isinstance(answer, dict):
            return None
        tier = answer.get("choice")
        confidence = answer.get("confidence")
        if tier not in _TIER_NAMES or not isinstance(confidence, (int, float)):
            return None
        return DeciderVerdict(tier=str(tier), confidence=float(confidence), latency_ms=latency_ms)
