from __future__ import annotations

import asyncio
import time
from pathlib import Path

from frack_router.auto_route import (
    AUTO_PROFILES,
    LONG_CONTEXT_GUARD_TOKENS,
    choose_auto,
    choose_universal,
    verify_escalate_threshold,
)
from frack_router.bandit import MAX_BONUS, MIN_OBSERVATIONS, ModelBandit
from frack_router.turn0_classifier import Turn0Classifier


def test_expiry_bonus_prefers_expiring_workhorse_on_cold_start_only():
    available = {"gpt-6.1-sol", "claude-sonnet-5"}
    msgs = [{"role": "user", "content": "Implement a retry helper in client.py"}]
    # Without expiry bonus, gpt-6.1-sol wins workhorse order (B1+).
    d_normal = choose_universal(
        msgs,
        available=available,
        utilization={"gpt-6.1-sol": 10.0, "claude-sonnet-5": 10.0},
        provider_of={"gpt-6.1-sol": "openai", "claude-sonnet-5": "anthropic"},
    )
    assert d_normal.model == "gpt-6.1-sol"

    # With Claude 5h expiring soon with high unused quota, cold start picks claude-sonnet-5.
    d_exp = choose_universal(
        msgs,
        available=available,
        utilization={"gpt-6.1-sol": 10.0, "claude-sonnet-5": 10.0},
        provider_of={"gpt-6.1-sol": "openai", "claude-sonnet-5": "anthropic"},
        expiry_bonus={"claude-sonnet-5": 45.0},
    )
    assert d_exp.model == "claude-sonnet-5"

    # On a warm sticky session, expiry bonus never breaks cache affinity.
    d_warm = choose_universal(
        msgs,
        available=available,
        sticky="gpt-6.1-sol",
        utilization={"gpt-6.1-sol": 10.0, "claude-sonnet-5": 10.0},
        provider_of={"gpt-6.1-sol": "openai", "claude-sonnet-5": "anthropic"},
        rate_of={"gpt-6.1-sol": 2.0, "claude-sonnet-5": 2.0},
        expiry_bonus={"claude-sonnet-5": 90.0},
    )
    assert d_warm.model == "gpt-6.1-sol"


def test_auxiliary_offload_routes_stateless_housekeeping_to_free_or_cheap():
    for prompt in (
        "Generate a concise title for this conversation in 3-5 words.",
        "Write a git commit message for these changes.",
        "Summarize the conversation so far so we can compact it.",
    ):
        d = choose_universal(
            [{"role": "user", "content": prompt}],
            available={"qwen3.8-27b", "gpt-6-luna", "gpt-6.1-sol"},
            prompt_tokens=800,
        )
        assert d.model == "qwen3.8-27b"
        assert d.reason == "auxiliary_offload"

        # If local GPU is unavailable, falls back to cheap tier (not workhorse).
        d_no_local = choose_universal(
            [{"role": "user", "content": prompt}],
            available={"gpt-6-luna", "gpt-6.1-sol"},
            prompt_tokens=800,
        )
        assert d_no_local.model == "gpt-6-luna"


def test_long_context_guard_tightens_b9_and_prefers_strong_on_cold_start():
    assert verify_escalate_threshold(50_000) == 3
    assert verify_escalate_threshold(LONG_CONTEXT_GUARD_TOKENS) == 2

    # Cold >90k prompt with turn0_strong prefers strong tier over workhorse when both fit.
    d_cold = choose_universal(
        [{"role": "user", "content": "Audit this whole architecture"}],
        available={"gpt-6.1-sol", "claude-opus-5-5"},
        context_of={"gpt-6.1-sol": 400_000, "claude-opus-5-5": 400_000},
        rate_of={"gpt-6.1-sol": 2.0, "claude-opus-5-5": 4.0},
        prompt_tokens=110_000,
        turn0_hint="turn0_strong",
    )
    assert d_cold.model == "claude-opus-5-5"

    # Protocol-pinned auto-gpt escalates on 2 verified failures above 90k tokens.
    msgs = [
        {"role": "user", "content": "Fix the race condition"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "bash", "arguments": '{"command":"pytest"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "1 failed in 0.2s"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "function": {"name": "bash", "arguments": '{"command":"pytest"}'}}]},
        {"role": "tool", "tool_call_id": "c2", "content": "1 failed in 0.2s"},
    ]
    dec = choose_auto(
        msgs,
        available={"gpt-6-sol", "gpt-5.6-sol", "gpt-6-astra"},
        sticky="gpt-6-sol",
        profile=AUTO_PROFILES["auto-gpt"],
        prompt_tokens=100_000,
    )
    assert dec.reason == "verification_streak_escalation"
    assert dec.model == "gpt-5.6-sol"


def test_turn0_classifier_save_load_and_cold_only_routing(tmp_path):
    model_path = tmp_path / "turn0-model.json"
    # Positive bias -> always predicts hard; negative bias -> predicts easy
    clf_hard = Turn0Classifier(weights=[0.0] * 64, bias=4.0, dim=64, meta={"samples": 100})
    clf_hard.save(model_path)
    loaded = Turn0Classifier.load(model_path)
    assert loaded is not None
    assert loaded.hint("Implement distributed cache", 500, mode="balanced") == "turn0_strong"

    d = choose_universal(
        [{"role": "user", "content": "Implement cache"}],
        available={"gpt-6.1-sol", "claude-opus-5-5"},
        turn0_hint="turn0_strong",
    )
    assert d.reason == "turn0_strong"
    assert d.model == "gpt-6.1-sol" or d.tier == "strong"

    # Warm sticky session ignores turn0_hint completely
    d_warm = choose_universal(
        [{"role": "user", "content": "Implement cache"}],
        available={"gpt-6.1-sol", "claude-opus-5-5"},
        sticky="gpt-6.1-sol",
        rate_of={"gpt-6.1-sol": 2.0, "claude-opus-5-5": 4.0},
        turn0_hint="turn0_strong",
    )
    assert d_warm.model == "gpt-6.1-sol"


def test_online_bandit_guardrails_and_reranking(tmp_path):
    state_path = tmp_path / "bandit.json"
    bandit = ModelBandit(state_path)
    # Below MIN_OBSERVATIONS -> returns empty bonus
    for _ in range(MIN_OBSERVATIONS - 1):
        bandit.record("gpt-6.1-sol", clean=False)
    assert bandit.bonus_for({"gpt-6.1-sol", "claude-sonnet-5"}) == {}

    # Cross MIN_OBSERVATIONS: degraded gpt-6.1-sol vs clean claude-sonnet-5
    bandit.record("gpt-6.1-sol", clean=False)
    for _ in range(MIN_OBSERVATIONS):
        bandit.record("claude-sonnet-5", clean=True)
    bonuses = bandit.bonus_for({"gpt-6.1-sol", "claude-sonnet-5"})
    assert bonuses["claude-sonnet-5"] > bonuses["gpt-6.1-sol"]
    assert all(-MAX_BONUS <= v <= MAX_BONUS for v in bonuses.values())

    # Cold start respects bandit bonus within same pressure/vetted band
    d = choose_universal(
        [{"role": "user", "content": "Refactor parser.py"}],
        available={"gpt-6.1-sol", "claude-sonnet-5"},
        utilization={"gpt-6.1-sol": 10.0, "claude-sonnet-5": 10.0},
        bandit_bonus=bonuses,
    )
    assert d.model == "claude-sonnet-5"

    # Reload from disk preserves state
    reloaded = ModelBandit(state_path)
    assert reloaded.snapshot()["claude-sonnet-5"]["obs"] == MIN_OBSERVATIONS
