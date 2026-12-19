"""Auto policy v2: cache-first failure handling.

Measured basis (18k Auto turns, 2026-10-24..11-05; see docs/AUTO_POLICY_V2.md):
a model or effort change on a warm prefix rewrites the cache (~9 turns of
cost); jumps cleared a failure next turn 7% of the time vs 30-40% for staying;
one jump captured the session on the expensive model for a median 27 turns.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from frack_router.auto_route import (
    AUTO_EFFORTS, AUTO_PROFILES, CACHE_TTL, K_BREAK, K_BREAK_JUMP,
    LARGE_PREFIX_TOKENS, RELEASE_MIN_TURNS, UNIVERSAL_TIERS, SessionCache,
    breaker_stage, cache_state, choose_auto, choose_universal, classify_tier,
    effort_for, failure_persisted, release_target, streak_position,
    tool_failure_signal, _is_readonly_command,
)

FIXTURE = Path(__file__).parent / "fixtures" / "verifier-lines.tsv"
PROVIDER = {"claude-opus-5": "anthropic", "gpt-5.6-sol": "openai",
            "claude-sonnet-5": "anthropic", "gpt-6.1-sol": "openai",
            "grok-4.7": "xai"}
RATE = {"claude-opus-5": 5.0, "gpt-5.6-sol": 4.0, "claude-sonnet-5": 2.0,
        "gpt-6.1-sol": 2.0, "grok-4.7": 2.0}
ALL = set(PROVIDER)
FAIL = "Traceback (most recent call last):\n  File 'x.py'\nAssertionError: boom"


def _call(name: str, command: str = "", call_id: str = "c1") -> dict:
    args = json.dumps({"command": command}) if command else "{}"
    return {"role": "assistant",
            "tool_calls": [{"id": call_id, "function": {"name": name, "arguments": args}}]}


def _tool(text: str, call_id: str = "c1") -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": text}


def _episode(*results: tuple[str, str, str], opening: str = "fix the failing test") -> list:
    """results: (tool name, command, output) — one assistant action each."""
    msgs = [{"role": "user", "content": opening}]
    for i, (name, command, out) in enumerate(results):
        cid = f"c{i}"
        msgs += [_call(name, command, cid), _tool(out, cid)]
    return msgs


def _labelled():
    rows = []
    for line in FIXTURE.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        label, text = line.split("\t", 1)
        rows.append((label == "TRUE", text))
    return rows


# --- B1 -------------------------------------------------------------------

def test_workhorse_order_prefers_the_lower_streak_rate_at_equal_price():
    workhorse = dict(UNIVERSAL_TIERS)["workhorse"]
    assert workhorse.index("gpt-6.1-sol") < workhorse.index("gpt-6-sol")
    assert workhorse[0] == "gpt-6.1-sol"
    assert workhorse.index("gpt-6-sol") < workhorse.index("claude-sonnet-5")


def test_start_of_session_lands_on_the_cheapest_workhorse():
    d = choose_universal(
        [{"role": "user", "content": "implement the parser and add tests"}],
        available=ALL, provider_of=PROVIDER, rate_of=RATE, prompt_tokens=8_000,
    )
    assert d.model == "gpt-6.1-sol"
    assert d.reason == "default" and d.tier == "workhorse"


# --- B2 -------------------------------------------------------------------

@pytest.mark.parametrize("sticky", ["claude-sonnet-5", "gpt-6.1-sol", "claude-opus-5"])
def test_failure_on_warm_large_prefix_keeps_model(sticky):
    msgs = _episode(("bash", "uv run pytest -q", FAIL), ("bash", "uv run pytest -q", FAIL))
    assert failure_persisted(msgs)
    d = choose_universal(msgs, available=ALL, provider_of=PROVIDER, rate_of=RATE,
                         sticky=sticky, prompt_tokens=LARGE_PREFIX_TOKENS)
    assert d.model == sticky
    assert d.reason == "failure_or_correction_cache_retained"
    first = choose_universal(_episode(("bash", "uv run pytest -q", FAIL)),
                             available=ALL, provider_of=PROVIDER, rate_of=RATE,
                             sticky=sticky, prompt_tokens=LARGE_PREFIX_TOKENS)
    assert first.model == sticky
    assert first.reason == "failure_first_cache_retained"


def test_failure_on_small_prefix_still_escalates():
    msgs = _episode(("bash", "uv run pytest -q", FAIL), ("bash", "uv run pytest -q", FAIL))
    d = choose_universal(msgs, available=ALL, provider_of=PROVIDER, rate_of=RATE,
                         sticky="claude-sonnet-5", prompt_tokens=LARGE_PREFIX_TOKENS - 1)
    assert d.model == "gpt-5.6-sol"
    assert d.reason == "failure_or_correction"


def test_pinned_profile_failure_on_warm_large_prefix_keeps_model():
    msgs = _episode(("bash", "uv run pytest -q", FAIL), ("bash", "uv run pytest -q", FAIL))
    d = choose_auto(msgs, available={"gpt-5.6-sol", "gpt-6-astra", "qwen3.8-27b", "claude-fable-5-1"},
                    sticky="gpt-5.6-sol", prompt_tokens=LARGE_PREFIX_TOKENS)
    assert d.model == "gpt-5.6-sol"
    assert d.reason == "failure_or_correction_cache_retained"
    reason, tier = classify_tier(msgs, sticky="gpt-5.6-sol", prompt_tokens=LARGE_PREFIX_TOKENS)
    assert reason == "failure_or_correction" and tier == "strong"


def test_an_unusable_sticky_is_not_retained_on_failure():
    msgs = _episode(("bash", "uv run pytest -q", FAIL), ("bash", "uv run pytest -q", FAIL))
    d = choose_universal(msgs, available=ALL, provider_of=PROVIDER, rate_of=RATE,
                         sticky="claude-sonnet-5", prompt_tokens=LARGE_PREFIX_TOKENS,
                         utilization={"claude-sonnet-5": 99.0})
    assert d.model != "claude-sonnet-5"


# --- B7 -------------------------------------------------------------------

def test_every_hand_labelled_true_failure_still_counts():
    """The safety direction: precision work must not hide a real failure."""
    for is_real, line in _labelled():
        if is_real:
            assert tool_failure_signal(_episode(("bash", "uv run pytest -q", line))), line


def test_listing_and_ok_true_lines_are_not_failures():
    assert not tool_failure_signal(_episode(
        ("bash", "uv run pytest -q", '2076:TERMINAL_JOB_STATUSES = frozenset(("succeeded", "failed"))')))
    assert not tool_failure_signal(_episode(
        ("bash", "uv run pytest -q", "756-                        AND e.label = 'WebRTC connect failed')")))
    assert not tool_failure_signal(_episode(
        ("bash", "uv run pytest -q", '{"canary": "studio-media", "checks": [{"name": "x", "ok": true}], "failed": 0}')))


def test_hand_labelled_false_positives_do_not_count_when_read_through_a_shell():
    """Every FALSE line in the fixture was source or a log read via grep/cat/
    journalctl. Through such a command the output is inspection."""
    for is_real, line in _labelled():
        if not is_real:
            assert not tool_failure_signal(_episode(("bash", "rg -n failed src/ | head -40", line))), line
            assert not tool_failure_signal(_episode(("shell", "journalctl --user -u brain --since '1h ago' --no-pager", line))), line


@pytest.mark.parametrize("command,readonly", [
    ("grep -rn failed src/", True),
    ("rg -n 'def x' a.py | head -20; sed -n '10,40p' a.py", True),
    ("cd /srv && git log --oneline | head -5", True),
    ("journalctl --user -u x --since '1h ago' --no-pager | rg -i error", True),
    ("systemctl --user status foo.service --no-pager", True),
    ("git status --short | head -40; uv run python scripts/llm_backend_canary.py", False),
    ("cat x.py && uv run pytest -q", False),
    ("uv run pytest -q", False),
    ("sed -i 's/a/b/' x.py", False),
    ("echo $(rm -rf build)", False),
    ("", False),
])
def test_shell_command_is_inspection_only_when_every_segment_reads(command, readonly):
    assert _is_readonly_command(command) is readonly


def test_compound_command_with_a_real_run_still_reports_its_failure():
    msgs = _episode(("bash", "git status --short | head; uv run python scripts/canary.py",
                     "On branch main\n" + FAIL))
    assert tool_failure_signal(msgs)


# --- streak_position (B3 input) -------------------------------------------

def test_streak_counts_failing_actions_and_resets_after_clean_pass():
    msgs = [{"role": "user", "content": "fix"},
            _call("bash", "uv run pytest", "a"), _tool(FAIL, "a"), _tool(FAIL, "b"),
            _call("bash", "uv run pytest", "c"), _tool(FAIL, "c"),
            _call("bash", "rg -n boom src/", "d"), _tool("src/x.py:3: boom failed", "d")]
    assert streak_position(msgs) == 2
    # A clean passing test run resets the consecutive failure streak to 0!
    after_pass = msgs + [_call("bash", "uv run pytest", "e"), _tool("3 passed", "e")]
    assert streak_position(after_pass) == 0
    # And cli.py logs grep/tail/ls is read-only inspection, never a failure:
    log_read = after_pass + [_call("shell", "uv run python cli.py logs grep 'Traceback' --since 20m", "f"),
                             _tool("youtube_vod_exporter.log:348: Traceback (most recent call last):", "f")]
    assert streak_position(log_read) == 0
    assert not tool_failure_signal(log_read)
    assert streak_position(_episode()) == 0


def test_streak_resets_at_a_new_episode():
    msgs = _episode(("bash", "uv run pytest", FAIL), ("bash", "uv run pytest", FAIL))
    msgs += [{"role": "user", "content": "ok, now add the docs"}]
    assert streak_position(msgs) == 0


# --- B3/B4/B5 pure functions (shadow in this release) ---------------------

def test_effort_never_leaves_medium_or_high():
    for provider in ("openai", "anthropic", "xai", "antigravity", "vllm"):
        for cold in (True, False):
            for pos in (0, 1, K_BREAK, K_BREAK + K_BREAK_JUMP):
                for live in (True, False):
                    assert effort_for(provider, "failure_first", cold, pos, live) in AUTO_EFFORTS


def test_effort_high_only_on_cold_live_failure_or_breaker():
    assert effort_for("openai", "failure_or_correction", False, K_BREAK - 1, True) == "medium"
    assert effort_for("openai", "failure_or_correction", True, 1, True) == "high"
    assert effort_for("openai", "failure_or_correction", True, 1, False) == "medium"
    assert effort_for("anthropic", "failure_or_correction", False, K_BREAK, True) == "high"
    assert effort_for("xai", "failure_or_correction", True, 1, True) == "medium"


def test_breaker_raises_effort_then_jumps_once_per_episode():
    assert breaker_stage(K_BREAK - 1, latched=None) is None
    assert breaker_stage(K_BREAK, latched=None) == "effort_high"
    assert breaker_stage(K_BREAK + K_BREAK_JUMP, latched=None) == "model_jump"
    # After a jump the counter restarts from the jump: no ping-pong.
    assert breaker_stage(K_BREAK + K_BREAK_JUMP + 1, latched=("model_jump", K_BREAK + K_BREAK_JUMP)) is None
    assert breaker_stage(2 * K_BREAK + K_BREAK_JUMP, latched=("model_jump", K_BREAK + K_BREAK_JUMP)) == "effort_high"


def test_cold_cache_triggers():
    prev = SessionCache(model="claude-sonnet-5", effort="medium", prompt_tokens=100_000,
                        cached_tokens=99_000, ts=1_000.0, episode_index=3, turns=30,
                        failures_by_episode={}, breaker=None)
    assert cache_state(None, 1_001.0, 100_000, "anthropic") == "COLD"
    assert cache_state(prev, 1_000.0 + CACHE_TTL["anthropic"] + 1, 100_000, "anthropic") == "COLD"
    assert cache_state(prev, 1_000.0 + CACHE_TTL["anthropic"] - 1, 100_000, "anthropic") == "WARM"
    assert cache_state(prev, 1_000.0 + CACHE_TTL["openai"] - 1, 100_000, "openai") == "WARM"
    assert cache_state(prev, 1_010.0, 60_000, "anthropic") == "COLD"   # compaction
    # A previous-turn cache miss is not a trigger: that turn already rewrote it.
    missed = replace(prev, cached_tokens=0)
    assert cache_state(missed, 1_010.0, 100_000, "anthropic") == "WARM"


def test_release_only_at_a_clean_boundary_after_enough_turns():
    cheap = ("claude-sonnet-5", "gpt-6.1-sol")
    ok = dict(sticky="gpt-5.6-sol", rate_of=RATE, usable_workhorses=cheap, session_turns=RELEASE_MIN_TURNS,
              failures_prev_episode=0, failures_this_episode=0, is_boundary=True, correction=False)
    assert release_target(**ok) == "claude-sonnet-5"
    assert release_target(**{**ok, "sticky": "gpt-6.1-sol"}) is None            # not expensive
    assert release_target(**{**ok, "session_turns": RELEASE_MIN_TURNS - 1}) is None
    assert release_target(**{**ok, "failures_prev_episode": 1}) is None
    assert release_target(**{**ok, "is_boundary": False}) is None
    assert release_target(**{**ok, "correction": True}) is None
    assert release_target(**{**ok, "usable_workhorses": ()}) is None


def test_mixed_pytest_summary_and_json_passed_false_count_as_failures():
    mixed = "FAILED tests/test_x.py::test_stop\n1 failed, 5 passed in 0.42s"
    msgs = _episode(("bash", "uv run pytest -q", mixed), ("run_public_tests", "", '{"passed": false}'))
    assert tool_failure_signal(msgs) is True
    assert failure_persisted(msgs) is True
    assert streak_position(msgs) == 2
    recovered = msgs + [_call("bash", "uv run pytest -q", "ok1"), _tool("6 passed in 0.30s", "ok1")]
    assert tool_failure_signal(recovered) is False


def test_auto_gpt_escalates_on_three_consecutive_failures_and_retains_upgrade():
    avail = {"gpt-6-luna", "gpt-6-sol", "gpt-6.1-sol", "gpt-5.6-sol", "gpt-6-astra"}
    prof = AUTO_PROFILES["auto-gpt"]
    # 2 failures on warm prefix: B2 stays on gpt-6-sol
    two = _episode(("bash", "pytest", FAIL), ("bash", "pytest", FAIL))
    assert choose_auto(two, available=avail, sticky="gpt-6-sol", profile=prof,
                       prompt_tokens=LARGE_PREFIX_TOKENS).model == "gpt-6-sol"
    # 3 consecutive failures: B9 escalates out of gpt-6-sol to gpt-5.6-sol
    three = _episode(("bash", "pytest", FAIL), ("bash", "pytest", FAIL), ("bash", "pytest", FAIL))
    esc = choose_auto(three, available=avail, sticky="gpt-6-sol", profile=prof,
                      prompt_tokens=LARGE_PREFIX_TOKENS)
    assert esc.model == "gpt-5.6-sol"
    assert esc.reason == "verification_streak_escalation"
    # Subsequent large read/edit turn retains gpt-5.6-sol instead of dropping back to gpt-6-sol
    after_edit = three + [_call("edit_file", "", "e1"), _tool('{"written": "a.py"}', "e1"),
                          _call("read_file", "", "r1"), _tool("def ok(): pass", "r1"),
                          _call("edit_file", "", "e2"), _tool('{"written": "a.py"}', "e2")]
    kept = choose_auto(after_edit, available=avail, sticky="gpt-5.6-sol", profile=prof,
                       prompt_tokens=LARGE_PREFIX_TOKENS)
    assert kept.model == "gpt-5.6-sol"
