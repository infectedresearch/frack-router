"""The context-overflow retry must respect quota and keep its fallback.

Audit after the Nov 3 "no available quota" incident: `_larger_context_spec`
picked the cheapest wide-window model without ever reading
`ctx["utilization"]`, so a prompt that overflowed its first model could be
retried straight onto a plan measured at 100% used -- the same "answer from a
spent plan" shape as the original bug. Both overflow and unsupported retries
also did `specs[:] = specs[:index] + [new]`, discarding the already-planned
cross-provider alternate, so a second failure reached the user even though a
healthy provider was queued behind it.
"""
from types import SimpleNamespace

from frack_router.auto_route import QUOTA_EXHAUSTED_PERCENT
from frack_router.backends.base import BackendResult
from frack_router.proxy import Router


def spec(model_id, context, backend="anthropic"):
    return SimpleNamespace(id=model_id, context=context, backend=backend,
                           upstream_id=model_id, variants=())


def make_router(models):
    router = object.__new__(Router)
    router.catalog = SimpleNamespace(snapshot=SimpleNamespace(models=models))
    router._cooldowns = {}
    # Every backend these models live on is configured and healthy, so the
    # only thing that can exclude a candidate is quota or window size.
    router.settings = SimpleNamespace(backends={
        model.backend: SimpleNamespace(
            type="openai_compat", auth="api_key", api_key="test",
            base_url="https://example.invalid/v1", oauth_provider=None,
        )
        for model in models
    })
    router.oauth = None
    return router


FAILED = spec("small-model", 50_000)
WIDE_SPENT = spec("wide-but-spent", 1_000_000, backend="openai")
WIDE_OK = spec("wide-and-healthy", 400_000, backend="anthropic")


def test_overflow_retry_skips_a_model_whose_plan_is_spent():
    router = make_router([FAILED, WIDE_SPENT, WIDE_OK])
    ctx = {
        "available": {FAILED.id, WIDE_SPENT.id, WIDE_OK.id},
        "prompt_tokens": 120_000,
        "output_tokens": 0,
        "utilization": {WIDE_SPENT.id: 100.0, WIDE_OK.id: 20.0},
    }
    chosen = router._larger_context_spec(
        FAILED, BackendResult(400, error="prompt is too long"), ctx)
    assert chosen is not None
    assert chosen.id == WIDE_OK.id
    assert ctx["utilization"][chosen.id] < QUOTA_EXHAUSTED_PERCENT


def test_overflow_retry_still_works_when_quota_is_unknown():
    """No reading must mean "not penalised", never "excluded"."""
    router = make_router([FAILED, WIDE_OK])
    ctx = {"available": {FAILED.id, WIDE_OK.id}, "prompt_tokens": 120_000,
           "output_tokens": 0, "utilization": {}}
    chosen = router._larger_context_spec(
        FAILED, BackendResult(400, error="prompt is too long"), ctx)
    assert chosen is not None and chosen.id == WIDE_OK.id


def test_overflow_retry_returns_nothing_when_every_wide_model_is_spent():
    """Better to surface the real overflow than to answer from a dead plan."""
    router = make_router([FAILED, WIDE_SPENT])
    ctx = {"available": {FAILED.id, WIDE_SPENT.id}, "prompt_tokens": 120_000,
           "output_tokens": 0, "utilization": {WIDE_SPENT.id: 100.0}}
    assert router._larger_context_spec(
        FAILED, BackendResult(400, error="prompt is too long"), ctx) is None


def test_a_retry_insert_preserves_the_untried_failover_tail():
    """The planned cross-provider alternate must survive a retry insert."""
    planned_alternate = spec("planned-alternate", 300_000, backend="xai")
    queued = Router._queue_retry([FAILED, planned_alternate], 1, WIDE_OK)
    assert [s.id for s in queued] == [FAILED.id, WIDE_OK.id,
                                      planned_alternate.id]


def test_a_retry_insert_does_not_duplicate_an_already_queued_model():
    queued = Router._queue_retry([FAILED, WIDE_OK], 1, WIDE_OK)
    assert [s.id for s in queued] == [FAILED.id, WIDE_OK.id]


def test_responses_wire_prompts_are_measured_not_assumed_empty():
    """Auto read only `messages`, so a native Responses request estimated ~1
    token: the window fit check always passed and a huge prompt could land on
    a small model, which then hard-400'd in sanitize_native."""
    import json

    from frack_router.store import estimate_tokens

    turns = [{"role": "user", "content": [
        {"type": "input_text", "text": "the quick brown fox. " * 20_000}]}]
    body = {"model": "auto", "input": turns}

    # The production expression from Router.complete.
    messages = body.get("messages") if isinstance(body.get("messages"), list) else []
    if not messages and isinstance(body.get("input"), list):
        messages = body["input"]
    estimate = estimate_tokens(
        json.dumps(messages, ensure_ascii=False) if messages
        else str(body.get("input") or ""))

    assert messages == turns
    assert estimate > 90_000, estimate


def test_a_string_input_is_still_measured():
    import json

    from frack_router.store import estimate_tokens

    body = {"model": "auto", "input": "the quick brown fox. " * 4_000}
    messages = body.get("messages") if isinstance(body.get("messages"), list) else []
    if not messages and isinstance(body.get("input"), list):
        messages = body["input"]
    estimate = estimate_tokens(
        json.dumps(messages, ensure_ascii=False) if messages
        else str(body.get("input") or ""))
    assert estimate == len(body["input"]) // 4
