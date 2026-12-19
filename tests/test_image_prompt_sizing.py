"""A vision prompt must not be charged as if its base64 were prose.

Nov 3: an OpenCode session with 4 inline screenshots measured 297k prompt
tokens upstream, but the chars/4 estimator called it 718k. Inflated by the
1.45 fit margin that became 1.04M, which is wider than every window on the
ladder, so `usable()` rejected the whole catalog, the ladder fell through to
the hardcoded DEFAULT_MODEL already measured at 100% used, and the user got
"no available quota" while Claude, Grok and Gemini all had headroom. The
same inflated figure also suppressed the cross-provider failover attempt.
"""
import base64
import json
import random

import pytest

from frack_router.auto_route import (
    QUOTA_EXHAUSTED_PERCENT,
    UNIVERSAL_TIERS,
    choose_universal,
)
from frack_router.store import BLOB_MIN_CHARS, IMAGE_TOKENS, estimate_tokens

ALL = {m for _, models in UNIVERSAL_TIERS for m in models}
PROVIDER = {
    m: ("openai" if m.startswith("gpt") else "anthropic" if m.startswith("claude")
        else "xai_api" if m.endswith("-api") else "xai" if m.startswith("grok")
        else "antigravity" if m.startswith("gemini") else "local")
    for m in ALL
}
# A screenshot's base64 payload: huge in characters, fixed in tokens. It must be
# genuinely encoded binary, because the estimator deliberately does NOT collapse
# a low-diversity run -- "AAAA..." is text, not a payload.
PAYLOAD = base64.b64encode(random.Random(0).randbytes(300_000)).decode()
SHOT = "data:image/jpeg;base64," + PAYLOAD


def vision_messages(images: int = 4, prose: int = 40_000):
    return [{"role": "user", "content": [
        {"type": "text", "text": "the quick brown fox. " * (prose // 20)},
        *({"type": "image_url", "image_url": {"url": SHOT}} for _ in range(images)),
    ]}]


def test_base64_payload_is_priced_per_image_not_per_character():
    prose, images = 40_000, 4
    body = json.dumps(vision_messages(images, prose), ensure_ascii=False)
    estimate = estimate_tokens(body)
    # The blobs alone are 1.6M characters; charging them as text was the bug.
    assert len(body) > 1_600_000
    assert len(body) // 4 > 400_000  # what the old estimator would have said
    # Prose is still charged per character, the images at a flat rate each.
    text_only = estimate_tokens(json.dumps(vision_messages(0, prose)))
    assert estimate == pytest.approx(text_only + images * IMAGE_TOKENS,
                                     rel=0.02)
    assert estimate < 150_000
    assert estimate > text_only


def test_an_image_still_costs_more_than_the_text_it_displaces():
    """Dropping the blob entirely would under-reserve the real window."""
    one = estimate_tokens(json.dumps(vision_messages(1, 1_000)))
    two = estimate_tokens(json.dumps(vision_messages(2, 1_000)))
    assert two - one == pytest.approx(IMAGE_TOKENS, rel=0.01)
    assert IMAGE_TOKENS >= 14_000  # least-squares fit over served rollouts


def test_text_only_estimates_are_unchanged():
    assert estimate_tokens("hello " * 1000) == len("hello " * 1000) // 4
    assert estimate_tokens("") == 0
    assert estimate_tokens("hi") == 1


def test_every_wire_format_that_carries_an_image_is_sized_the_same():
    """The first fix only matched `data:...;base64,`, so the Anthropic wire and
    URL-safe base64 silently kept the original over-count on their own paths."""
    payload = PAYLOAD
    shapes = [
        # OpenAI chat: data URL
        [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{payload}"}}]}],
        # Anthropic /v1/messages: no `data:` prefix, no `base64,` substring
        [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64",
                                         "media_type": "image/png", "data": payload}}]}],
        # URL-safe alphabet (-/_ instead of +//)
        [{"role": "user", "content": [
            {"type": "image_url", "image_url": {
                "url": "data:image/png;base64," + base64.urlsafe_b64encode(
                    random.Random(1).randbytes(300_000)).decode()}}]}],
    ]
    for shape in shapes:
        estimate = estimate_tokens(json.dumps(shape, ensure_ascii=False))
        assert estimate < IMAGE_TOKENS * 2, shape[0]["content"][0]["type"]


def test_a_blob_run_cannot_swallow_real_prose():
    """Only opaque runs with no prose punctuation are collapsed."""
    prose = "The quick brown fox jumps over the lazy dog. " * 400
    assert len(prose) > BLOB_MIN_CHARS
    assert estimate_tokens(prose) == len(prose) // 4
    # A long word-free run just under the threshold is still charged as text.
    short = "A" * (BLOB_MIN_CHARS - 1)
    assert estimate_tokens(short) == len(short) // 4


def test_low_diversity_runs_are_not_mistaken_for_encoded_binary():
    """Under-counting is the dangerous direction: it picks a window too small
    for the real prompt. Encoded binary is near-uniform over 64 characters, so
    anything with few distinct characters must stay priced as text."""
    for run in ("x" * 400_000,                 # repeated character
                "deadbeef" * 50_000,           # hex dump
                "0123456789" * 40_000,         # digits only
                "=" * 300_000):                # padding/rule
        assert estimate_tokens(run) == len(run) // 4, run[:12]


def test_vision_session_routes_to_a_model_with_headroom_not_a_spent_one():
    """The exact Nov 3 shape: OpenAI spent, everyone else healthy."""
    messages = vision_messages()
    prompt = estimate_tokens(json.dumps(messages, ensure_ascii=False))
    context = {m: 200_000 for m in ALL}
    utilization = {m: 100.0 for m in ALL if PROVIDER[m] == "openai"}

    decision = choose_universal(
        messages, available=set(ALL), sticky="gpt-5.6-sol",
        utilization=utilization, provider_of=PROVIDER, context_of=context,
        prompt_tokens=prompt, estimated=True,
    )
    assert decision.reason != "no_model_available"
    assert utilization.get(decision.model, 0.0) < QUOTA_EXHAUSTED_PERCENT
    assert PROVIDER[decision.model] != "openai"
    # A normal ladder pick, not the "nothing fits anywhere" escape hatch: four
    # screenshots must still fit a 200k window after the fit margin.
    assert decision.reason != "widest_window_with_headroom"
    assert decision.tier != "unlisted"


def test_unfittable_prompt_prefers_headroom_over_the_default_model():
    """Even if no window fits, never answer from a plan measured as spent."""
    utilization = {m: 100.0 for m in ALL if PROVIDER[m] == "openai"}
    decision = choose_universal(
        [{"role": "user", "content": "implement the retry helper"}],
        available=set(ALL), sticky="gpt-5.6-sol", utilization=utilization,
        provider_of=PROVIDER, context_of={m: 1_000 for m in ALL},
        prompt_tokens=5_000_000, estimated=True,
    )
    assert decision.reason == "widest_window_with_headroom"
    assert utilization.get(decision.model, 0.0) < QUOTA_EXHAUSTED_PERCENT
    assert decision.degraded is True


def test_fallback_prefers_the_widest_window_not_merely_the_freshest_plan():
    """Ranking quota ahead of window size let a lightly-used 8k model win and
    the prompt that fit nowhere then died in sanitize_request's hard 400."""
    tiny = sorted(ALL)[0]
    utilization = {m: 95.0 for m in ALL} | {tiny: 10.0}
    context = {m: 200_000 for m in ALL} | {tiny: 8_000}
    decision = choose_universal(
        [{"role": "user", "content": "implement the retry helper"}],
        available=set(ALL), utilization=utilization, provider_of=PROVIDER,
        context_of=context, prompt_tokens=5_000_000, estimated=True,
    )
    assert decision.reason == "widest_window_with_headroom"
    assert context[decision.model] == 200_000
    assert decision.model != tiny


def test_genuinely_exhausted_everything_still_answers():
    decision = choose_universal(
        [{"role": "user", "content": "hi"}], available=set(ALL),
        utilization={m: 100.0 for m in ALL}, provider_of=PROVIDER,
    )
    assert decision.model and decision.degraded is True
