"""Regression cover for the failure that burned ~900k tokens silently.

`auto` is advertised as a generic model, so OpenCode never added Anthropic
cache breakpoints and every turn was billed uncached while still succeeding.
Nothing errored, so nothing caught it. These tests make that impossible.
"""
import json

import httpx
from fastapi.testclient import TestClient

from frack_router.app import create_app
from frack_router.backends.anthropic import (
    ensure_cache_breakpoints,
    openai_to_anthropic,
)
from frack_router.capture_codec import decode_json
from frack_router.config import ModelSpec
from frack_router.proxy import CacheGuard, _sticky_for_session
from tests.conftest import make_settings

BIG = "reference material. " * 1200  # comfortably past the cacheable minimum


def count_cc(obj):
    if isinstance(obj, dict):
        return int("cache_control" in obj) + sum(count_cc(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(count_cc(v) for v in obj)
    return 0


def test_breakpoints_are_added_when_the_client_supplies_none():
    payload = openai_to_anthropic({
        "messages": [{"role": "system", "content": BIG},
                     {"role": "user", "content": "hello"}],
        "tools": [{"type": "function", "function": {"name": "read"}}],
    }, "claude-sonnet-5")
    assert count_cc(payload) == 0
    assert ensure_cache_breakpoints(payload) == 3
    assert payload["system"][-1]["cache_control"] == {"type": "ephemeral"}
    assert payload["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert payload["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert count_cc(payload) <= 4          # Anthropic's hard maximum


def test_client_supplied_breakpoints_are_never_overridden():
    payload = openai_to_anthropic({
        "messages": [{"role": "system", "content": BIG},
                     {"role": "user", "content": "hi", "cache_control": {"type": "ephemeral"}}],
    }, "claude-sonnet-5")
    before = count_cc(payload)
    assert before == 1
    assert ensure_cache_breakpoints(payload) == 0
    assert count_cc(payload) == before


def test_tiny_prompts_are_left_alone():
    payload = openai_to_anthropic({"messages": [{"role": "user", "content": "hi"}]},
                                  "claude-sonnet-5")
    assert ensure_cache_breakpoints(payload) == 0


def test_auto_routed_anthropic_request_reaches_the_provider_cacheable(tmp_path):
    """The exact bug: `auto` -> Anthropic must not leave without breakpoints."""
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={
            "id": "m1", "type": "message", "role": "assistant",
            "content": [{"type": "text", "text": "ok"}],
            "usage": {"input_tokens": 10, "output_tokens": 2,
                      "cache_creation_input_tokens": 9000, "cache_read_input_tokens": 0}})

    base = make_settings(tmp_path)
    settings = make_settings(tmp_path, models=base.models + (
        ModelSpec(id="claude-sonnet-5", name="Sonnet 5", backend="anthropic",
                  upstream_id="claude-sonnet-5", context=1000000, output=64000),
        ModelSpec(id="auto", name="Auto", backend="openai", upstream_id="auto",
                  context=400000, output=32000),
    ))
    with TestClient(create_app(settings, transport=httpx.MockTransport(handler))) as client:
        raw = client.post("/admin/keys", headers={"X-Admin-Token": "admin-secret"},
                          json={"label": "t"}).json()["key"]
        r = client.post("/v1/chat/completions",
                        headers={"Authorization": f"Bearer {raw}", "x-session-id": "s1"},
                        json={"model": "auto", "messages": [
                            {"role": "system", "content": BIG},
                            {"role": "user", "content": "add a retry helper to the client"}]})
        assert r.status_code == 200, r.text
        assert r.headers["x-frack-backend"] == "anthropic"

    assert sent, "no upstream request captured"
    assert count_cc(sent[-1]) >= 1, "auto-routed Anthropic request had no cache breakpoint"

    with __import__("sqlite3").connect(settings.db_path) as conn:
        upstream = decode_json(conn.execute("SELECT upstream_json FROM rollouts").fetchone()[0])
    assert count_cc(upstream) >= 1, "capture proves the breakpoint never reached the provider"


def test_guard_trips_only_on_sustained_large_uncached_traffic():
    guard = CacheGuard(min_prompt_tokens=20_000, consecutive=3,
                       wasted_tokens=150_000, block=True)
    args = dict(session="s1", backend="anthropic", model="claude-sonnet-5")

    # Small prompts are ignored entirely.
    assert guard.observe(**args, prompt_tokens=500, cached_tokens=0) is None
    # Large but not yet enough evidence.
    assert guard.observe(**args, prompt_tokens=60_000, cached_tokens=0) is None
    assert guard.observe(**args, prompt_tokens=60_000, cached_tokens=0) is None
    assert guard.check("s1", "anthropic") is None
    # Third strike past the wasted-token floor trips it.
    trip = guard.observe(**args, prompt_tokens=60_000, cached_tokens=0)
    assert trip and trip["consecutive_uncached"] == 3
    assert trip["wasted_input_tokens"] == 180_000
    assert guard.check("s1", "anthropic") is not None
    # A different session is unaffected.
    assert guard.check("s2", "anthropic") is None


def test_a_single_cache_hit_clears_the_guard():
    guard = CacheGuard(min_prompt_tokens=1_000, consecutive=2,
                       wasted_tokens=1_000, block=True)
    args = dict(session="s1", backend="anthropic", model="claude-sonnet-5")
    guard.observe(**args, prompt_tokens=50_000, cached_tokens=0)
    assert guard.observe(**args, prompt_tokens=50_000, cached_tokens=0)
    assert guard.check("s1", "anthropic")
    guard.observe(**args, prompt_tokens=50_000, cached_tokens=49_000)
    assert guard.check("s1", "anthropic") is None


def test_anthropic_cache_writes_are_not_reported_as_uncached_regressions():
    """Live session: 469k Sonnet + 223k Sonnet + 123k Haiku were cache writes."""
    guard = CacheGuard(min_prompt_tokens=20_000, consecutive=3,
                       wasted_tokens=150_000, block=True)
    for model, prompt, when in (
        ("claude-sonnet-5", 468_689, 0),
        ("claude-sonnet-5", 223_357, 85),
        ("claude-haiku-4-5", 123_151, 5_274),
    ):
        assert guard.observe(
            session="long-session", backend="anthropic", model=model,
            prompt_tokens=prompt, cached_tokens=0,
            cache_write_tokens=prompt - 2, observed_at=when,
        ) is None
    assert guard.check("long-session", "anthropic") is None


def test_guard_only_counts_repeated_missing_cache_on_same_prefix():
    guard = CacheGuard(min_prompt_tokens=20_000, consecutive=3,
                       wasted_tokens=150_000, block=True)
    def miss(model, prompt, when):
        return guard.observe(
            session="s", backend="anthropic", model=model,
            prompt_tokens=prompt, cached_tokens=0, observed_at=when,
        )

    assert miss("claude-sonnet-5", 468_689, 0) is None
    assert miss("claude-sonnet-5", 223_357, 85) is None  # compaction
    assert miss("claude-haiku-4-5", 123_151, 5_274) is None  # later model
    assert guard.check("s", "anthropic", model="claude-haiku-4-5") is None
    assert miss("claude-haiku-4-5", 123_200, 5_285) is None
    trip = miss("claude-haiku-4-5", 123_400, 5_295)
    assert trip and trip["consecutive_uncached"] == 3
    assert guard.check("s", "anthropic", model="claude-haiku-4-5") is not None
    assert guard.check("s", "anthropic", model="claude-sonnet-5") is None


def test_large_followup_keeps_a_plausibly_warm_model_across_user_turns():
    backend = {"gpt-5.6-sol": "openai", "claude-sonnet-5": "anthropic"}
    # The live miss: Sol's last cached turn was 44 minutes before a new
    # episode; without affinity the router cold-started on Haiku.
    assert _sticky_for_session((3, "gpt-5.6-sol", 0), 4, 104_086, backend, 2640) == "gpt-5.6-sol"
    assert _sticky_for_session((3, "gpt-5.6-sol", 0), 4, 104_086, backend, 4000) is None
    assert _sticky_for_session((3, "claude-sonnet-5", 0), 4, 104_086, backend, 400) is None
    assert _sticky_for_session((3, "gpt-5.6-sol", 0), 4, 500, backend, 60) is None


def test_guard_halts_the_session_instead_of_burning_the_plan(tmp_path):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, json={
            "id": "m1", "type": "message", "role": "assistant",
            "content": [{"type": "text", "text": "ok"}],
            # Provider reports no caching at all: the silent-burn signature.
            "usage": {"input_tokens": 60000, "output_tokens": 2}})

    base = make_settings(tmp_path)
    settings = make_settings(tmp_path, models=base.models + (
        ModelSpec(id="claude-sonnet-5", name="Sonnet 5", backend="anthropic",
                  upstream_id="claude-sonnet-5", context=1000000, output=64000),
    ))
    with TestClient(create_app(settings, transport=httpx.MockTransport(handler))) as client:
        raw = client.post("/admin/keys", headers={"X-Admin-Token": "admin-secret"},
                          json={"label": "t"}).json()["key"]
        headers = {"Authorization": f"Bearer {raw}", "x-session-id": "burn"}
        body = {"model": "claude-sonnet-5",
                "messages": [{"role": "user", "content": BIG}]}
        codes = [client.post("/v1/chat/completions", headers=headers, json=body).status_code
                 for _ in range(5)]
        assert codes[:3] == [200, 200, 200]
        assert codes[3] == 503 and codes[4] == 503, "guard must stop the burn"
        assert len(calls) == 3, "no further upstream spend after tripping"
        guard = client.get(
            "/admin/health", headers={"X-Admin-Token": "admin-secret"}
        ).json()["routing"]["cache_guard"]
        assert guard["blocking"] is True
        assert guard["tripped"][0]["consecutive_uncached"] == 3


def test_unmetered_backend_is_watched_but_never_halts():
    guard = CacheGuard(min_prompt_tokens=20_000, consecutive=3, wasted_tokens=150_000, block=True)
    trip = None
    for _ in range(6):
        trip = guard.observe(
            session="s", backend="vllm_coder", model="qwen3.8-27b",
            prompt_tokens=40_000, cached_tokens=0, metered=False,
        )
        assert trip is None
        assert guard.check("s", "vllm_coder", metered=False) is None
    assert guard.tripped == {}
    assert guard.watched["vllm_coder:s"]["consecutive_uncached"] == 6
    assert guard.status()["watched"][0]["backend"] == "vllm_coder"


def test_metered_backend_still_trips_on_the_same_pattern():
    guard = CacheGuard(min_prompt_tokens=20_000, consecutive=3, wasted_tokens=150_000, block=True)
    for _ in range(2):
        assert guard.observe(
            session="s", backend="anthropic", model="claude-sonnet-5",
            prompt_tokens=60_000, cached_tokens=0, metered=True,
        ) is None
    trip = guard.observe(
        session="s", backend="anthropic", model="claude-sonnet-5",
        prompt_tokens=60_000, cached_tokens=0,
    )
    assert trip is not None
    assert guard.check("s", "anthropic")["wasted_input_tokens"] == 180_000
    import time
    trip["at"] = time.time() - 601
    assert guard.check("s", "anthropic") is None


def test_a_recent_real_cache_hit_does_not_let_three_misses_halt():
    guard = CacheGuard(min_prompt_tokens=20_000, consecutive=3, wasted_tokens=150_000, block=True)
    start = 1_800_000_000.0
    assert guard.observe(
        session="s", backend="xai_api", model="grok-4.5-api",
        prompt_tokens=140_000, cached_tokens=139_000, observed_at=start,
    ) is None
    for offset in (30, 60, 90):
        assert guard.observe(
            session="s", backend="xai_api", model="grok-4.5-api",
            prompt_tokens=140_000 + offset, cached_tokens=0, observed_at=start + offset,
        ) is None
    assert guard.check("s", "xai_api") is None
    for offset in (1000, 1010, 1020):
        guard.observe(
            session="s", backend="xai_api", model="grok-4.5-api",
            prompt_tokens=150_000, cached_tokens=0, observed_at=start + offset,
        )
    assert guard.check("s", "xai_api") is not None


def test_xai_text_block_collapses_to_the_string_form():
    from frack_router.backends.openai_compat import OpenAICompatBackend
    from frack_router.config import BackendSpec

    spec = BackendSpec(
        name="xai_api", type="openai_compat", base_url="https://api.x.ai/v1",
        api_key_env="XAI_API_KEY", oauth_provider="xai_api", api_key="x",
    )
    payload = OpenAICompatBackend(spec, None)._payload(
        "grok-4.5",
        {"messages": [
            {"role": "user", "content": [{"type": "text", "text": "same words"}]},
            {"role": "user", "content": [{"type": "text", "text": "keep", "cache_control": {"type": "ephemeral"}}]},
        ]},
        True,
        {"x-session-id": "ses_abc"},
    )
    assert payload["messages"][0]["content"] == "same words"
    assert payload["messages"][1]["content"][0]["cache_control"]["type"] == "ephemeral"


def test_local_urls_are_unmetered_unless_explicit():
    from frack_router.config import is_local_base, metered_for

    assert is_local_base("http://127.0.0.1:8099/v1")
    assert is_local_base("http://127.0.0.1:11434/v1")
    assert not is_local_base("https://api.anthropic.com")
    assert metered_for({}, "http://127.0.0.1:8099/v1") is False
    assert metered_for({}, "https://api.anthropic.com") is True
    assert metered_for({"metered": True}, "http://127.0.0.1:8099/v1") is True
    assert metered_for({"metered": False}, "https://api.anthropic.com") is False


def test_unbilled_upstream_failures_do_not_halt_a_caching_session():
    """A mid-stream 'Overloaded' reports no usage; it is unmeasured, not uncached.

    Live trip (2026-10-23, session ses_eaa3c89e0ffelO): three claude-fable-5-1
    requests returned a 200 header and then an upstream 'Overloaded' /
    'Internal server error', so usage was absent and prompt_tokens fell back
    to the router's own ~177k estimate. The guard counted 3 x 177,007 =
    531,021 "wasted" tokens and blocked the session, eighteen seconds after a
    request that read 236,752 of 237,456 prompt tokens from cache.
    """
    guard = CacheGuard(min_prompt_tokens=20_000, consecutive=3,
                       wasted_tokens=200_000, block=True)
    args = dict(session="ses_live", backend="anthropic", model="claude-fable-5-1")

    # Healthy: the prefix is cached.
    assert guard.observe(**args, prompt_tokens=237_456, cached_tokens=236_752,
                         cache_write_tokens=702) is None

    # Three unbilled upstream failures in a row must not trip or block.
    for _ in range(3):
        assert guard.observe(**args, prompt_tokens=177_007, cached_tokens=0,
                             cache_write_tokens=0, usage_reported=False) is None
    assert guard.check("ses_live", "anthropic") is None

    # The next real request still caches, and the session stays usable.
    assert guard.observe(**args, prompt_tokens=240_000, cached_tokens=239_000,
                         cache_write_tokens=900) is None
    assert guard.check("ses_live", "anthropic") is None


def test_real_uncached_regression_still_halts():
    """The protection must survive the fix: measured zero-cache reads trip."""
    guard = CacheGuard(min_prompt_tokens=20_000, consecutive=3,
                       wasted_tokens=200_000, block=True)
    args = dict(session="ses_bad", backend="anthropic", model="claude-opus-5")
    trip = None
    for _ in range(3):
        trip = guard.observe(**args, prompt_tokens=180_000, cached_tokens=0,
                             cache_write_tokens=0) or trip
    assert trip is not None
    assert trip["consecutive_uncached"] == 3
    assert trip["wasted_input_tokens"] == 540_000
    assert guard.check("ses_bad", "anthropic") is not None
