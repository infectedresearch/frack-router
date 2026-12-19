from __future__ import annotations

import asyncio

import httpx

from frack_router.decider import DeciderClient


def test_decider_returns_and_caches_tier_per_episode():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(
            200,
            json={
                "tier": {
                    "choice": "workhorse",
                    "confidence": 0.72,
                    "type": "choice",
                }
            },
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            decider = DeciderClient("http://decider", client)
            first = await decider.tier_for_episode("session", 1, "fix the failing test")
            second = await decider.tier_for_episode("session", 1, "different text is ignored")
            return first, second

    first, second = asyncio.run(run())
    assert first is not None
    assert first.tier == "workhorse"
    assert first.confidence == 0.72
    assert second == first
    assert len(calls) == 1


def test_decider_coalesces_concurrent_calls_for_one_episode():
    calls = []

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        await asyncio.sleep(0.01)
        return httpx.Response(
            200,
            json={"tier": {"choice": "cheap", "confidence": 0.6}},
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            decider = DeciderClient("http://decider", client)
            return await asyncio.gather(
                decider.tier_for_episode("session", 1, "hello"),
                decider.tier_for_episode("session", 1, "hello"),
            )

    first, second = asyncio.run(run())
    assert first == second
    assert len(calls) == 1


def test_decider_fails_open_on_transport_http_and_bad_payloads():
    cases = [
        httpx.ConnectError("down"),
        httpx.Response(500, json={"error": "down"}),
        httpx.Response(200, content=b"not json"),
        httpx.Response(200, json={"tier": {"choice": "bogus", "confidence": 1}}),
        httpx.Response(200, json={"tier": {"choice": "cheap"}}),
    ]

    async def run(case):
        def handler(request: httpx.Request) -> httpx.Response:
            if isinstance(case, Exception):
                raise case
            return case

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            decider = DeciderClient("http://decider", client)
            return await decider.tier_for_episode("session", 1, "hello")

    for case in cases:
        assert asyncio.run(run(case)) is None


def test_decider_skips_empty_opening_text():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            decider = DeciderClient("http://decider", client)
            return await decider.tier_for_episode("session", 1, "  ")

    assert asyncio.run(run()) is None
    assert calls == []
