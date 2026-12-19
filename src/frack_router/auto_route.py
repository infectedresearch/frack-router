from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

AUTO_ID = "auto"
AUTO_POLICY_VERSION = "auto-2026-12-15.1"
DEFAULT_MODEL = "gpt-5.6-sol"
EASY_MODEL = "qwen3.8-27b"
CREATIVE_MODEL = "claude-fable-5-1"
ADVANCED_MODEL = "gpt-6-astra"
AUTO_MODELS = frozenset({EASY_MODEL, DEFAULT_MODEL, CREATIVE_MODEL, ADVANCED_MODEL})


@dataclass(frozen=True, slots=True)
class AutoProfile:
    """Ordered, cost-aware preferences per tier.

    Each tuple is cheapest-capable first. `spill` is the last resort and is also
    ordered by cost, so an unavailable tier degrades to the cheapest model that
    can still do the work rather than to whatever sorts first alphabetically.
    """

    easy: tuple[str, ...]
    default: tuple[str, ...]
    creative: tuple[str, ...]
    advanced: tuple[str, ...]
    # Last resort, ordered general-purpose-capable first. Never cheapest-first:
    # an escalation tier (a failure, a correction) must not degrade to a weaker
    # model just because its preferred pick is unavailable.
    spill: tuple[str, ...]

    def models(self) -> frozenset[str]:
        return frozenset(self.easy + self.default + self.creative + self.advanced + self.spill)

    def tier(self, name: str) -> tuple[str, ...]:
        return getattr(self, name)


# OpenCode resolves a model's SDK statically from `provider.npm`, so an Auto id
# whose backend varies per request cannot advertise a native SDK and falls back
# to the generic chat-completions path (no encrypted-reasoning replay, no native
# cache controls). Protocol-pinned profiles keep every candidate inside one
# provider family, so Auto gets the same native efficiency as an explicit pick.
#
# Relative token cost (input/output per MTok) drives the ordering:
#   haiku-4.5 1/5 · sonnet-5 2/10 · sonnet-4.6 3/15 · opus-5 5/25 · fable-5.1 10/50
#   gpt-5.4-mini 0.75/4.5 · gpt-5.4 2.5/15 · sol 4/20 · astra 10/50
#   grok-4.3 1.25/2.5 · grok-4.6 2/6 · grok-4.7 2/6
AUTO_PROFILES: dict[str, AutoProfile] = {
    # Mixed family: cheapest tier is the free local box.
    AUTO_ID: AutoProfile(
        easy=(EASY_MODEL, DEFAULT_MODEL),
        default=(DEFAULT_MODEL, ADVANCED_MODEL, CREATIVE_MODEL),
        creative=(CREATIVE_MODEL, DEFAULT_MODEL, ADVANCED_MODEL),
        advanced=(ADVANCED_MODEL, DEFAULT_MODEL, CREATIVE_MODEL),
        spill=(DEFAULT_MODEL, ADVANCED_MODEL, CREATIVE_MODEL, EASY_MODEL),
    ),
    "auto-gpt": AutoProfile(
        easy=("gpt-6-luna", "gpt-5.6-luna", "gpt-5.4-mini", "gpt-5.4", DEFAULT_MODEL),
        default=("gpt-6-sol", "gpt-6.1-sol", DEFAULT_MODEL, "gpt-5.4", ADVANCED_MODEL),
        creative=(DEFAULT_MODEL, ADVANCED_MODEL),
        advanced=(DEFAULT_MODEL, ADVANCED_MODEL, "gpt-6.1-sol", "gpt-6-sol"),
        spill=("gpt-6-sol", DEFAULT_MODEL, "gpt-5.4", ADVANCED_MODEL, "gpt-6-luna", "gpt-5.4-mini"),
    ),
    "auto-claude": AutoProfile(
        easy=("claude-haiku-4-5", "claude-sonnet-5", "claude-sonnet-4-6"),
        default=("claude-sonnet-5", "claude-sonnet-4-6", "claude-opus-5"),
        # Fable is the creative specialist and the priciest Claude: earn it.
        creative=(CREATIVE_MODEL, "claude-opus-5", "claude-sonnet-5"),
        advanced=("claude-opus-5-5", "claude-opus-5", "claude-sonnet-5", "claude-sonnet-4-6"),
        spill=(
            "claude-sonnet-5", "claude-sonnet-4-6", "claude-opus-5-5", "claude-opus-5",
            CREATIVE_MODEL, "claude-haiku-4-5",
        ),
    ),
    "auto-grok": AutoProfile(
        easy=("grok-4.3", "grok-4.3-api", "grok-4.7", "grok-4.7-api", "grok-4.6", "grok-4.6-api"),
        default=("grok-4.7", "grok-4.7-api", "grok-4.6", "grok-4.6-api", "grok-4.5", "grok-4.5-api", "grok-4.3", "grok-4.3-api"),
        creative=("grok-4.7", "grok-4.7-api", "grok-4.6", "grok-4.6-api", "grok-4.3", "grok-4.3-api"),
        advanced=("grok-4.7", "grok-4.7-api", "grok-4.6", "grok-4.6-api", "grok-4.5", "grok-4.5-api", "grok-4.3", "grok-4.3-api"),
        spill=("grok-4.7", "grok-4.7-api", "grok-4.6", "grok-4.6-api", "grok-4.5", "grok-4.5-api", "grok-4.3", "grok-4.3-api"),
    ),
}


# The universal ladder: one interface, many providers, ordered by how much of a
# plan each rung burns. Tier names are capability levels, not vendors, so the
# router can always find "something not too stupid" even when a plan is spent.
UNIVERSAL_TIERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("free", (EASY_MODEL, "qwen3.5-35b")),
    ("cheap", (
        "gpt-6-luna", "gpt-5.6-luna", "gpt-5.4-mini", "claude-haiku-4-5",
        "grok-4.3", "grok-4.3-api",
    )),
    # Paired multi-turn task trials (FL-TR-2026-04, 2026-11-15): OpenAI Sol
    # workhorses matched frontier completions (8/11 vs 8/11) with ~3-4k generated
    # tokens/task and 86-97% cache hits, whereas claude-sonnet-5 spun 37-47k
    # thinking tokens, rejected edits, and cost +46% MORE than claude-opus-5-5.
    ("workhorse", (
        "gpt-6.1-sol", "gpt-6-sol", "claude-sonnet-5",
        "grok-4.7", "grok-4.7-api", "grok-4.6", "grok-4.6-api",
        "gpt-5.4", "claude-sonnet-4-6",
    )),
    ("strong", (
        "gpt-6-sol", "gpt-6.1-sol", DEFAULT_MODEL, "claude-opus-5-5",
        "claude-opus-5", "grok-4.5", "grok-4.5-api",
    )),
    ("frontier", (ADVANCED_MODEL, CREATIVE_MODEL)),
)
_TIER_INDEX = {name: i for i, (name, _) in enumerate(UNIVERSAL_TIERS)}
_DATED_SNAPSHOT = re.compile(r"-\d{8}$")
# Where each classifier verdict wants to land on that ladder.
_REASON_TIER = {
    "easy_read_prompt": "free",
    "read_only_tool_loop": "free",
    "auxiliary_offload": "free",
    "turn0_cheap": "cheap",
    "default": "workhorse",
    "turn0_strong": "strong",
    "context_risk": "strong",
    "creative_artifact": "frontier",
    "advanced_complexity": "frontier",
    "failure_first": "workhorse",
    "failure_or_correction": "strong",
    "verification_streak_escalation": "strong",
}
_FAILURE_REASONS = frozenset({"failure_first", "failure_or_correction", "verification_streak_escalation"})


def tier_index_name(ladder, model: str) -> str | None:
    for name, models in ladder:
        if model in models:
            return name
    return None


# Creative work has a designated specialist; everything else prefers cost order.
_REASON_PREFERRED = {
    "creative_artifact": (CREATIVE_MODEL, "claude-opus-5"),
    "advanced_complexity": (ADVANCED_MODEL, "claude-opus-5"),
    "failure_or_correction": (ADVANCED_MODEL, DEFAULT_MODEL, "claude-opus-5"),
}
# Treat a plan window this close to its cap as unusable, so we step sideways to
# another provider before the vendor starts rejecting us.
QUOTA_EXHAUSTED_PERCENT = 98.0
# Ordinary plan headroom should not demote a proven coding workhorse. Start
# preferring a healthy alternate only when the current model approaches the
# actual cap, not when a weekly window has merely crossed 75%.
QUOTA_PRESSURE_PERCENT = 90.0
# How many of the most recent tool results can keep an episode escalated.
FAILURE_WINDOW = 2
# Switching model mid-episode abandons the prompt cache: the new model cannot
# read the old one's cached prefix and must rewrite it. Only switch when the
# saving clearly beats that rebuild.
SWITCH_MIN_SAVING = 1.30
# A cold rewrite of a large prefix costs more than one smarter turn. Failure
# escalation may still leave the sticky model when the prompt is short.
LARGE_PREFIX_TOKENS = 20_000
# A short new question on a long transcript is not an easy read. Below this,
# a genuinely small prompt may still use the cheap tier.
EASY_MAX_PROMPT_TOKENS = 12_000
# Stepping down a tier mid-episode rewrites the cache. A 2.5x list-price gap
# (Opus -> Sonnet) was not enough: that flap was half the bill. A 5x gap
# (Astra -> Sonnet) still moves.
DOWN_SWITCH_MIN_SAVING = 3.0
# chars/4 undercounted a live prompt by 1.28x (158,469 estimated, 202,426
# actual). 1.25 still selected a 200k model for that prompt. Pad estimates so
# a window that cannot hold the prompt is not chosen. Measured counts (replay)
# are not padded.
ESTIMATE_FIT_MARGIN = 1.45

# Policy v2 (cache-first failure handling), measured 2026-10-24..11-05 on
# 18k Auto turns: a model or effort change on a warm prefix rewrites the cache
# (~9 turns of cost); jumps cleared the next turn 7% of the time against 30-40%
# for staying; one jump then captured the session on the expensive model for a
# median 27 turns (39% of Auto spend). So: stay on a warm cache, break a stuck
# streak late, release an expensive model at a clean boundary, and only decide
# freely when the cache is cold anyway.
# Policy B9 (2026-11-15 paired task study): 1-2 failures stay on the warm
# workhorse (B2), clearing most issues without a rewrite. At 3 consecutive
# verified failures in the same episode (`H10` across both OpenAI and Universal
# campaigns), a non-strong workhorse is genuinely stuck; escalate once to the
# strong tier (same provider first) and release later via B4.
K_VERIFY_ESCALATE = 3
LONG_CONTEXT_GUARD_TOKENS = 90_000
K_VERIFY_ESCALATE_LONG_CTX = 2
K_BREAK = 10               # verified failures in an episode before effort high
K_BREAK_JUMP = 5           # further failures before a cross-provider jump


def verify_escalate_threshold(prompt_tokens: int) -> int:
    """B9 + long-context guard: tighten streak threshold from 3 -> 2 above 90k tokens."""
    return K_VERIFY_ESCALATE_LONG_CTX if prompt_tokens >= LONG_CONTEXT_GUARD_TOKENS else K_VERIFY_ESCALATE
RELEASE_RATE_RATIO = 1.5   # sticky must cost this much more than the workhorse
RELEASE_MIN_TURNS = 20     # session turns before a deliberate down-switch
COMPACTION_SHRINK = 0.7    # prompt shrank this much: the client compacted
# Idle seconds after which the provider has dropped the prefix. Measured:
# Anthropic gone at 6 min; OpenAI still warm at 25 min (600 is the safe floor);
# Google gone between 6 and 12 min.
CACHE_TTL = {"anthropic": 300, "openai": 600, "antigravity": 300, "xai": 300}
CACHE_TTL_DEFAULT = 300
AUTO_EFFORTS = ("medium", "high")  # never none/low (asymmetry), never xhigh/max
EFFORT_FLOOR = "medium"
# Providers where a change of effort forks the prompt cache (measured: 0% hit
# after medium->high on gpt-6-sol, gpt-5.6-sol, claude-sonnet-5). Google kept
# 91% across effort changes.
EFFORT_FORKS_CACHE = frozenset({"openai", "anthropic"})


@dataclass(slots=True)
class SessionCache:
    """What the router last sent for a session: the cache-state input (B5)."""
    model: str
    effort: str
    prompt_tokens: int
    cached_tokens: int
    ts: float
    episode_index: int
    turns: int
    failures_by_episode: dict[int, int]
    breaker: tuple[str, int] | None  # (stage, streak at latch) for this episode


def cache_state(prev: SessionCache | None, now: float, est_prompt: int, provider: str) -> str:
    """COLD when the rewrite is already paid, so routing may decide freely.

    A previous-turn cache miss is deliberately not a trigger: that turn
    rewrote the prefix, so this one is warm.
    """
    if prev is None:
        return "COLD"
    if now - prev.ts > CACHE_TTL.get(provider, CACHE_TTL_DEFAULT):
        return "COLD"
    if prev.prompt_tokens and est_prompt and est_prompt < COMPACTION_SHRINK * prev.prompt_tokens:
        return "COLD"
    return "WARM"


def effort_for(provider: str, reason: str, cold: bool, streak_pos: int, live_failure: bool) -> str:
    """medium, except where high is free or the streak is stuck (B3, B5)."""
    if provider in EFFORT_FORKS_CACHE:
        if streak_pos >= K_BREAK:
            return "high"
        if cold and live_failure and streak_pos >= 1:
            return "high"
        return EFFORT_FLOOR
    if provider == "antigravity":
        # B6: effort does not fork Google's cache; a persisted failure may use it.
        return "high" if reason == "failure_or_correction" else EFFORT_FLOOR
    return EFFORT_FLOOR


def breaker_stage(streak_pos: int, latched: tuple[str, int] | None) -> str | None:
    """B3. Counts restart from a jump so the breaker cannot ping-pong providers."""
    base = latched[1] if latched and latched[0] == "model_jump" else 0
    position = streak_pos - base
    if position >= K_BREAK + K_BREAK_JUMP and not (latched and latched[0] == "model_jump"):
        return "model_jump"
    if position >= K_BREAK:
        return "effort_high"
    return None


def release_target(
    *, sticky: str | None, rate_of: dict[str, float], usable_workhorses: tuple[str, ...],
    session_turns: int, failures_prev_episode: int, failures_this_episode: int,
    is_boundary: bool, correction: bool,
) -> str | None:
    """B4. Leave an expensive sticky model at a clean episode boundary."""
    if not (sticky and is_boundary and not correction and usable_workhorses):
        return None
    if session_turns < RELEASE_MIN_TURNS or failures_prev_episode or failures_this_episode:
        return None
    cheap = usable_workhorses[0]
    here, there = rate_of.get(sticky), rate_of.get(cheap)
    if here is None or there is None or cheap == sticky:
        return None
    if here < RELEASE_RATE_RATIO * there:
        return None
    return cheap


@dataclass(frozen=True, slots=True)
class UniversalDecision:
    model: str
    reason: str
    tier: str
    requested_tier: str
    degraded: bool
    policy_version: str
    candidates: tuple[str, ...]


def promotions_path() -> Path:
    override = os.environ.get("FRACK_PROMOTIONS_PATH")
    if override:
        return Path(override)
    from .config import ROOT
    return ROOT / "data" / "ladder-promotions.json"


def load_promotions(path: Path | None = None) -> dict[str, Any]:
    """Vetted automatic additions. Missing or disabled means none."""
    empty: dict[str, Any] = {"version": "", "models": []}
    if os.environ.get("FRACK_PROMOTIONS") == "off":
        return empty
    path = path or promotions_path()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return empty
    models = raw.get("models") if isinstance(raw, dict) else None
    if not isinstance(models, list):
        return empty
    clean = []
    for row in models:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            continue
        try:
            rate = float(row["rate"])
            context = int(row["context"])
        except (KeyError, TypeError, ValueError):
            continue
        if rate < 0 or context <= 0 or row.get("tier") not in _TIER_INDEX:
            continue
        clean.append({
            "id": row["id"], "tier": row["tier"], "rate": rate, "context": context,
            "probed_at": row.get("probed_at"),
        })
    return {"version": str(raw.get("version") or ""), "models": clean}


def policy_version() -> str:
    version = load_promotions().get("version") or ""
    if version:
        return f"{AUTO_POLICY_VERSION}+{version}"
    return AUTO_POLICY_VERSION


def tier_for_input_rate(rate: float) -> str:
    """Where a catalog price belongs. Unknown prices never enter this function."""
    if rate <= 0:
        return "free"
    if rate < 1.5:
        return "cheap"
    if rate < 3.5:
        return "workhorse"
    if rate < 8:
        return "strong"
    return "frontier"


def _insert_promotion(
    ordered: list[str], promo: dict[str, Any], hand: set[str],
    rate_of: dict[str, float], context_of: dict[str, int],
) -> None:
    model = promo["id"]
    if model in ordered:
        return
    rate = float(promo["rate"])
    context = int(promo["context"])
    for index, existing in enumerate(ordered):
        if existing not in hand:
            continue
        existing_rate = rate_of.get(existing)
        existing_ctx = context_of.get(existing)
        if existing_rate is None or existing_ctx is None or rate >= existing_rate:
            continue
        if context < existing_ctx:
            continue
        ordered.insert(index, model)
        return


def expand_tiers(
    available: set[str],
    rate_of: dict[str, float],
    promotions: list[dict[str, Any]] | None = None,
    context_of: dict[str, int] | None = None,
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Keep the hand-ordered ladder, and slot in newer catalog models by price.

    A model with no list price stays off the ladder. Dated snapshot ids
    (``claude-haiku-4-5-20251001``) are the same model under another name.
    Promotions are vetted: they sit ahead of the dearer incumbent they beat.
    """
    listed = {model for _, models in UNIVERSAL_TIERS for model in models}
    context_of = context_of or {}
    incoming: dict[str, list[tuple[float, str]]] = {name: [] for name, _ in UNIVERSAL_TIERS}
    promoted = {row["id"] for row in promotions or []}
    for model in available:
        if model in listed or model in promoted or _DATED_SNAPSHOT.search(model):
            continue
        rate = rate_of.get(model)
        if rate is None:
            continue
        incoming[tier_for_input_rate(rate)].append((rate, model))
    merged: list[tuple[str, tuple[str, ...]]] = []
    for name, models in UNIVERSAL_TIERS:
        ordered = list(models)
        for promo in promotions or []:
            if promo.get("tier") == name:
                _insert_promotion(ordered, promo, listed, rate_of, context_of)
        for rate, model in sorted(incoming[name]):
            insert_at = len(ordered)
            for index, existing in enumerate(ordered):
                existing_rate = rate_of.get(existing)
                if existing_rate is not None and existing_rate > rate:
                    insert_at = index
                    break
            ordered.insert(insert_at, model)
        merged.append((name, tuple(ordered)))
    return tuple(merged)


def classify_tier(
    messages: list[Any] | None,
    sticky: str | None = None,
    prompt_tokens: int = 0,
) -> tuple[str, str]:
    """Reuse the existing policy, but answer in ladder terms."""
    # Include the sticky model in the candidate set so session affinity is
    # recognised for every rung of the ladder, not just the legacy four. The
    # policy still lets a failure or a context blow-up outrank stickiness.
    widened = frozenset(AUTO_MODELS) | ({sticky} if sticky else frozenset())
    decision = choose_auto(
        messages,
        available=set(widened),
        sticky=sticky,
        allowed=widened,
        profile=AUTO_PROFILES[AUTO_ID],
        prompt_tokens=prompt_tokens,
    )
    reason = (
        decision.reason.replace("_fallback", "").replace("_profile", "")
        .replace("_cache_retained", "")
    )
    if reason == "sticky_tool_loop":
        return "sticky_tool_loop", "workhorse"
    return reason, _REASON_TIER.get(reason, "workhorse")


def choose_universal(
    messages: list[Any] | None,
    *,
    available: set[str],
    sticky: str | None = None,
    utilization: dict[str, float] | None = None,
    provider_of: dict[str, str] | None = None,
    context_of: dict[str, int] | None = None,
    prompt_tokens: int = 0,
    rate_of: dict[str, float] | None = None,
    output_tokens: int = 0,
    output_of: dict[str, int] | None = None,
    estimated: bool = False,
    promotions: list[dict[str, Any]] | None = None,
    expiry_bonus: dict[str, float] | None = None,
    bandit_bonus: dict[str, float] | None = None,
    turn0_hint: str | None = None,
) -> UniversalDecision:
    """Pick the cheapest capable model across every provider.

    Never fails outright: if the wanted tier is unusable we walk down the ladder
    and flag the answer as degraded rather than refusing to serve.
    """
    utilization = utilization or {}
    provider_of = provider_of or {}
    context_of = context_of or {}
    rate_of = rate_of or {}
    output_of = output_of or {}
    expiry_bonus = expiry_bonus or {}
    bandit_bonus = bandit_bonus or {}
    promos = load_promotions()["models"] if promotions is None else promotions
    ladder = expand_tiers(set(available), rate_of, promos, context_of)
    listed = {model for _, models in UNIVERSAL_TIERS for model in models}
    listed.update(row["id"] for row in promos)
    version = policy_version() if promotions is None else AUTO_POLICY_VERSION
    candidates = tuple(sorted(available))
    reason, wanted = classify_tier(messages, sticky, prompt_tokens)
    # Learned turn-0 classifier hint (cold-start only, never breaks a warm cache).
    if sticky is None and reason == "default" and turn0_hint in ("turn0_cheap", "turn0_strong"):
        reason = turn0_hint
        wanted = _REASON_TIER[turn0_hint]

    def reserved_output(model: str) -> int:
        # An omitted max_tokens is filled with the model's output cap before the
        # request is sent. Reserving 0 here selected Qwen, then vLLM rejected
        # 49,153 input + 16,384 output against a 65,536 window.
        cap = max(0, output_of.get(model, 0))
        asked = max(0, output_tokens)
        if asked and cap:
            return min(asked, cap)
        return asked or cap

    def fits(model: str) -> bool:
        limit = context_of.get(model)
        if not (limit and prompt_tokens):
            return True
        # An estimate is a floor. A measured count is not, but the completion
        # still has to fit in the same window (the Qwen 64k miss). Equality is
        # not safe: vLLM rejects a total one token over the limit.
        scale = ESTIMATE_FIT_MARGIN if estimated else 1.0
        return prompt_tokens * scale + reserved_output(model) < limit

    def usable(model: str) -> bool:
        return (
            model in available
            and utilization.get(model, 0.0) < QUOTA_EXHAUSTED_PERCENT
            and fits(model)
        )

    # A large prompt needs a large *window*, not a smarter model. Jumping to the
    # strong tier here paid frontier rates for what a cheap wide-context model
    # handles fine.
    def tier_index(model: str) -> int | None:
        for index, (_, models) in enumerate(ladder):
            if model in models:
                return index
        return None

    def grok_headroom(model: str) -> float:
        # Grok API peers compete with OAuth Grok on remaining headroom.
        # Other models stay at 0 so a healthy workhorse still beats Grok.
        if model.startswith("grok-"):
            return utilization.get(model, 0.0)
        return 0.0

    # A large prompt needs a large window, not a smarter model. But the sticky
    # model already has the prefix cached. Leaving it to save rate rewrites
    # that prefix, which our traffic shows costs more than the rate gap.
    if reason == "context_risk" and sticky and usable(sticky):
        return UniversalDecision(sticky, f"{reason}_cache_retained", "context_fit", wanted,
                                 False, version, candidates)
    # A failure on a warm large prefix stays put (policy B2). Switching model
    # rewrote the cache 74% of the time and cleared the failure next turn 7%
    # of the time; staying cleared it 30-40%. The breaker (B3) handles the
    # streaks that never clear.
    if reason in _FAILURE_REASONS and sticky and usable(sticky) and prompt_tokens >= LARGE_PREFIX_TOKENS:
        return UniversalDecision(sticky, f"{reason}_cache_retained",
                                 tier_index_name(ladder, sticky) or wanted, wanted,
                                 False, version, candidates)
    if reason == "context_risk":
        # Long-context break-even guard: a plain large prompt still starts on a
        # cheap wide workhorse, unless the cold-start classifier flagged it hard.
        min_tier = (
            _TIER_INDEX["strong"]
            if (sticky is None and prompt_tokens >= LONG_CONTEXT_GUARD_TOKENS and turn0_hint == "turn0_strong")
            else _TIER_INDEX["workhorse"]
        )
        roomy = sorted(
            (m for m in available if usable(m) and context_of.get(m, 0)),
            key=lambda m: (
                0 if (tier_index(m) or 0) >= min_tier else 1,
                0 if (tier_index(m) or 0) >= _TIER_INDEX["workhorse"] else 1,
                0 if utilization.get(m, 0.0) < QUOTA_PRESSURE_PERCENT else 1,
                0 if m in listed else 1,
                -(expiry_bonus.get(m, 0.0) if sticky is None else 0.0),
                grok_headroom(m),
                rate_of.get(m, float("inf")), -context_of.get(m, 0),
            ),
        )
        if roomy:
            return UniversalDecision(roomy[0], reason, "context_fit", wanted, False,
                                     version, candidates)

    def pressure(model: str) -> int:
        """Coarse headroom band.

        Unknown is deliberately *neutral*, not best: a provider that exposes no
        quota endpoint must not outrank one we can see is healthy, or we would
        route straight into a plan that is silently spent.
        """
        used = utilization.get(model)
        if used is None:
            return 1
        if used < QUOTA_PRESSURE_PERCENT:
            return 0
        return 1 if used < QUOTA_EXHAUSTED_PERCENT else 2

    def rank(model: str) -> tuple[int, int]:
        # Prefer staying with the session's provider: switching costs a cold
        # cache, which our own traffic shows dominates token burn.
        same_provider = (
            sticky is not None
            and provider_of.get(model)
            and provider_of.get(model) == provider_of.get(sticky)
        )
        return (0 if same_provider else 1, pressure(model))

    # A sticky tool loop keeps the current model unless it just became unusable.
    if reason == "sticky_tool_loop" and sticky and usable(sticky):
        return UniversalDecision(sticky, reason, wanted, wanted, False,
                                 version, candidates)

    wanted_index = _TIER_INDEX[wanted]
    preferred = _REASON_PREFERRED.get(reason, ())

    def pick(tier_models: tuple[str, ...]) -> str | None:
        options = [m for m in tier_models if usable(m)]
        if not options:
            return None
        for choice in preferred:
            if choice in options:
                return choice
        # On cold starts (`sticky is None`), gently favor providers with expiring-soon
        # high-headroom quota ("use it or lose it") and online bandit quality signals,
        # strictly within the same pressure band and vetted-model class.
        def _sort_key(m: str):
            exp = -expiry_bonus.get(m, 0.0) if sticky is None else 0.0
            bandit = -bandit_bonus.get(m, 0.0) if sticky is None else 0.0
            return (*rank(m), 0 if m in listed else 1, exp, bandit, grok_headroom(m), tier_models.index(m))

        return sorted(options, key=_sort_key)[0]

    # Try the wanted tier, then escalate (a specialist may live higher), then
    # degrade downward so we always answer with something.
    order = [wanted_index]
    order += [i for i in range(wanted_index + 1, len(UNIVERSAL_TIERS))]
    order += [i for i in range(wanted_index - 1, -1, -1)]
    for index in order:
        tier_name, tier_models = ladder[index]
        choice = pick(tier_models)
        if choice:
            # Switching mid-episode throws away the prompt cache (it is keyed per
            # model), so the new model must rewrite the whole prefix. Only move
            # if the new model is clearly cheaper, not merely different.
            if sticky and choice != sticky and usable(sticky) and rate_of:
                here, there = rate_of.get(sticky), rate_of.get(choice)
                sticky_tier, choice_tier = tier_index(sticky), tier_index(choice)
                same_tier = (
                    sticky_tier is not None
                    and choice_tier is not None
                    and choice_tier == sticky_tier
                )
                # A confirmed second failure or user correction is worth one
                # upward quality switch even on a large cached transcript.
                # Once upgraded, context-risk and same-tier damping retain the
                # stronger model instead of flapping back and re-prefilling.
                # Below LARGE_PREFIX_TOKENS a rewrite is cheap, so a confirmed
                # failure may still buy one upward switch. Large prefixes never
                # reach here on a failure reason (policy B2 above).
                escalating = (
                    reason == "failure_or_correction"
                    and prompt_tokens < LARGE_PREFIX_TOKENS
                    and sticky_tier is not None and choice_tier is not None
                    and choice_tier > sticky_tier
                ) or (
                    reason == "advanced_complexity" and not same_tier
                    and prompt_tokens < LARGE_PREFIX_TOKENS
                )
                needed = (
                    DOWN_SWITCH_MIN_SAVING
                    if sticky_tier is not None and choice_tier is not None and choice_tier < sticky_tier
                    else SWITCH_MIN_SAVING
                )
                if not escalating and here is not None and there is not None and there * needed > here:
                    return UniversalDecision(sticky, f"{reason}_cache_retained", tier_name,
                                             wanted, False, version, candidates)
            return UniversalDecision(
                choice, reason if index == wanted_index else f"{reason}_{tier_name}",
                tier_name, wanted, index < wanted_index,
                version, candidates,
            )
    # Nothing on the ladder is configured/available: fall back to anything left.
    for model in sorted(available, key=rank):
        if usable(model):
            return UniversalDecision(model, f"{reason}_unlisted", "unlisted", wanted,
                                     True, version, candidates)
    # Every model failed `usable`, which mixes two very different causes: a
    # spent plan (hard) and a window too small for an *estimated* prompt size
    # (soft, and the estimate is a floor we deliberately inflate). Returning
    # DEFAULT_MODEL here sent the turn to a model already measured at 100%
    # used and answered a 429 while other providers had headroom. Prefer the
    # widest window among models that still have quota, and only fall back to
    # the default when no model has any headroom at all.
    with_headroom = [
        model for model in available
        if utilization.get(model, 0.0) < QUOTA_EXHAUSTED_PERCENT
    ]
    if with_headroom:
        # Widest window first, *then* quota pressure. Ranking pressure first
        # let a lightly-used 8k model beat a 200k one and the prompt that did
        # not fit anywhere then died in sanitize_request's hard 400 instead --
        # the soft miss turning hard again, which is the whole bug.
        best = min(with_headroom, key=lambda m: (
            -context_of.get(m, 0), pressure(m), rate_of.get(m, float("inf")), m,
        ))
        return UniversalDecision(best, "widest_window_with_headroom", "unlisted",
                                 wanted, True, version, candidates)
    return UniversalDecision(DEFAULT_MODEL, "no_model_available", "none", wanted,
                             True, version, candidates)


def is_auto(model_id: str) -> bool:
    return model_id in AUTO_PROFILES


def auto_candidates(model_id: str) -> frozenset[str]:
    if model_id == AUTO_ID:
        # The universal interface may use every rung of the ladder.
        return frozenset(m for _, models in UNIVERSAL_TIERS for m in models)
    profile = AUTO_PROFILES.get(model_id)
    return profile.models() if profile else AUTO_MODELS
_FAIL = re.compile(
    r"(?:\bTraceback\b|\bAssertionError\b|\bFAILED\b|\bFAILURE\b|"
    r"\b[1-9]\d*\s+failed\b|\btests?\s+failed\b|\bexit code\s+[1-9]\d*\b|"
    r'\bnpm ERR!\b|"passed"\s*:\s*false\b)',
    re.I,
)
_PASS = re.compile(
    r"(?:\b[1-9]\d*\s+passed\b|\b0\s+failed\b|\ball tests passed\b|"
    r"\btests?\s+passed\b|\bexit code\s+0\b)",
    re.I,
)
_CORRECTION = re.compile(
    r"^(?:no\b|wrong\b|try again\b|that(?:'s| is) wrong\b|"
    r"not what i (?:asked|meant)\b|you misunderstood\b)",
    re.I,
)
_EASY_PROMPT = re.compile(
    r"\b(?:read|show|find|search|grep|list|locate|inspect|summari[sz]e|"
    r"explain|recap|what does|what did we|what have we|where is|look at)\b",
    re.I,
)
# Stateless housekeeping calls from coding agents (title generation, compaction
# summaries, commit-message drafts, short log/diff summaries) do not share a
# warm prefix cache and can always run on the free/cheap tier.
_AUXILIARY_PROMPT = re.compile(
    r"(?:generate\s+a\s+(?:short|brief|concise|descriptive)?\s*title|"
    r"title\s+for\s+this\s+(?:conversation|session|chat)|"
    r"write\s+a\s+(?:git\s+)?commit\s+message|generate\s+a\s+commit\s+message|"
    r"conventional\s+commit\s+message|"
    r"compact\s+this\s+conversation|summari[sz]e\s+the\s+conversation\s+so\s+far|"
    r"summari[sz]e\s+this\s+(?:diff|log|output|thread)|"
    r"in\s+[3-9]\s*(?:to|-)\s*\d+\s+words\b)",
    re.I,
)
_CHANGE_PROMPT = re.compile(
    r"\b(?:add|build|change|debug|delete|edit|fix|implement|migrate|refactor|"
    r"remove|rename|rewrite|ship|update|write)\b",
    re.I,
)
_EASY_TOOLS = frozenset({"read", "grep", "glob", "list", "ls", "search", "find"})
_CREATIVE_ARTIFACT = re.compile(
    r"\b(?:story|scene|screenplay|dialogue|poem|lyrics|narrative|character|"
    r"worldbuilding|tagline|brand voice|ad campaign|speech|emotional arc)\b",
    re.I,
)
_CREATIVE_STYLE = re.compile(
    r"\b(?:tone|voice|meter|point of view|imagery|metaphor|literary|evocative|"
    r"cinematic|humorous|satirical|dramatic)\b",
    re.I,
)
_ADVANCED_DIRECT = re.compile(
    r"\b(?:formal proof|prove the theorem|model checking|cryptographic protocol|"
    r"correctness proof|race condition|deadlock|data corruption)\b",
    re.I,
)
_ADVANCED_SYSTEM = re.compile(
    r"\b(?:distributed system|repository-wide|cross-service|multi-region|"
    r"consensus|linearizability|serializability|threat model)\b",
    re.I,
)
_ADVANCED_CONSTRAINT = re.compile(
    r"\b(?:consistency|concurrency|zero downtime|backward compatibility|"
    r"security boundar(?:y|ies)|data migration|performance|reliability|"
    r"fault tolerance|exactly-once)\b",
    re.I,
)


@dataclass(frozen=True, slots=True)
class AutoDecision:
    model: str
    reason: str
    policy_version: str
    candidates: tuple[str, ...]


def in_tool_loop(messages: list[Any] | None) -> bool:
    if not messages:
        return False
    last = messages[-1]
    return isinstance(last, dict) and last.get("role") == "tool"


def episode_parts(messages: list[Any] | None) -> tuple[int, list[Any]]:
    """Return the logical user turn and only messages belonging to that turn."""
    index = 0
    start = 0
    assistant_seen = False
    for pos, message in enumerate(messages or []):
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "user":
            if index == 0 or assistant_seen:
                index += 1
                start = pos
                assistant_seen = False
        elif role == "assistant" and index:
            assistant_seen = True
    return max(1, index), list((messages or [])[start:]) if index else []


def user_episode_index(messages: list[Any] | None) -> int:
    return episode_parts(messages)[0]


def current_episode_messages(messages: list[Any] | None) -> list[Any]:
    return episode_parts(messages)[1]


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for block in value:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and "text" in block:
                parts.append(str(block.get("text") or ""))
        return "\n".join(parts)
    return str(value)


def tool_result_text(messages: list[Any] | None) -> str:
    parts = []
    for msg in messages or []:
        if isinstance(msg, dict) and msg.get("role") == "tool":
            parts.append(_text(msg.get("content")))
    return "\n".join(parts)


def opening_user_text(messages: list[Any] | None) -> str:
    parts = []
    for message in current_episode_messages(messages):
        if not isinstance(message, dict):
            continue
        if message.get("role") == "assistant":
            break
        if message.get("role") == "user":
            parts.append(_text(message.get("content")))
    return "\n".join(parts).strip()


def is_correction(text: str) -> bool:
    return bool(_CORRECTION.search(text.strip()))


# A match inside a banner/heading is naming a *section*, not reporting an
# outcome: `=== Failed systemd units ===` above `0 loaded units listed` is a
# clean bill of health. Escalating on it upgraded a whole turn to the priciest
# tier because a health check said everything was fine.
_HEADING = re.compile(r"^\s*(?:[#=*-]{2,}|\[|<)?\s*$")
# An explicit zero count next to the match means the thing did not happen.
_ZERO_RESULT = re.compile(
    r"\b0\s+(?:loaded\s+units|units|failed|failures|errors?|problems?|tests?\s+failed)\b"
    r"|\bno\s+(?:failures?|errors?|failed\s+\w+|problems?)\b"
    r"|\bnothing\s+to\s+(?:do|report)\b",
    re.I,
)


# `grep -n` / `rg -n` listings and `NNN-` context lines quote source that merely
# contains a failure word. 17 of 40 hand-checked "failures" were such lines.
_LISTING_LINE = re.compile(r"^\s*(?:\S+:)?\d+[:-]")
_OK_TRUE = re.compile(r'"ok":\s*true', re.I)


def _is_real_failure(text: str, match: re.Match[str]) -> bool:
    """Decide whether a FAIL hit reports an outcome or merely names one."""
    line_start = text.rfind("\n", 0, match.start()) + 1
    line_end = text.find("\n", match.end())
    line = text[line_start : line_end if line_end != -1 else len(text)]
    # Heading/banner: decoration around the match and no substance on the line.
    stripped = line.replace(match.group(0), "")
    if _HEADING.fullmatch(stripped) and len(line) < 120:
        return False
    # A numbered listing line is quoted source, and a status line that says
    # ok:true is reporting health, whatever word appears beside it.
    if _LISTING_LINE.match(line) or _OK_TRUE.search(line):
        return False
    # A zero-count report in the same neighbourhood negates it.
    window = text[max(0, match.start() - 200) : match.end() + 200]
    return not _ZERO_RESULT.search(window)


_INSPECTION_TOOLS = frozenset({
    "read", "read_file", "grep", "glob", "view", "search", "webfetch",
    "list", "ls", "find", "cat",
})
_SHELL_TOOLS = frozenset({"bash", "shell", "execute", "exec", "run_command", "terminal"})
# A shell command whose every segment only reads (log tails, greps, git log)
# is inspection too: its output quotes failures, it does not produce them.
# Every segment must be read-only, or `git status; uv run pytest` would hide a
# real test failure behind its first word.
_READONLY_PROGRAM = re.compile(
    r"^\s*(?:sudo\s+(?:-n\s+)?)?(?:"
    r"grep|rg|cat|head|tail|less|more|sed\s+-n|awk|journalctl|ls|find|wc|stat|"
    r"sort|uniq|cut|tr|echo|printf|cd|pwd|which|type|file|du|df|env|date|true|"
    r"set|export|test|\[|"
    r"systemctl\s+(?:--user\s+)?(?:status|show|cat|is-active|is-enabled|list-\w+)|"
    r"git\s+(?:log|diff|show|status|blame|branch|rev-parse|ls-files|describe)|"
    r"(?:(?:uv\s+run\s+(?:--project\s+\S+\s+)?)?(?:\S*/)?python3?\s+)?(?:\S*/)?cli\.py\s+logs\s+(?:ls|tail|grep)\b"
    r")(?:\s|$)"
)
_SHELL_SEGMENT = re.compile(r"\s*(?:&&|\|\||;|\||\n)\s*")


def _is_readonly_command(command: str) -> bool:
    segments = [s for s in _SHELL_SEGMENT.split(command or "") if s.strip()]
    if not segments or "$(" in command or "`" in command:
        return False
    return all(_READONLY_PROGRAM.match(segment) for segment in segments)


def _tool_call_names(messages: list[Any] | None) -> dict[str, str]:
    return {call_id: name for call_id, (name, _) in _tool_call_info(messages).items()}


def _tool_call_info(messages: list[Any] | None) -> dict[str, tuple[str, str]]:
    """tool_call_id -> (tool name, shell command if any)."""
    info: dict[str, tuple[str, str]] = {}
    for msg in messages or []:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            fn = call.get("function") or {}
            name = str(fn.get("name") or call.get("name") or "").lower().split(".")[-1]
            call_id = str(call.get("id") or "")
            if not (call_id and name):
                continue
            command = ""
            args = fn.get("arguments") if isinstance(fn, dict) else None
            if args is None and isinstance(call.get("input"), dict):
                args = call["input"]
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = None
            if isinstance(args, dict):
                command = str(args.get("command") or args.get("cmd") or "")
            info[call_id] = (name, command)
    return info


def _is_inspection_tool(
    message: dict[str, Any], names: dict[str, Any]
) -> bool:
    call_id = str(message.get("tool_call_id") or "")
    known = names.get(call_id)
    command = ""
    if isinstance(known, tuple):
        known, command = known
    name = str(message.get("name") or known or "").lower().split(".")[-1]
    if name in _INSPECTION_TOOLS:
        return True
    return name in _SHELL_TOOLS and _is_readonly_command(command)


def _tool_verdict(text: str) -> str | None:
    """Return 'fail', 'pass', or None for a single non-inspection tool output.

    A pytest summary like `2 failed, 5 passed in 0.50s` puts `passed` after
    `failed` on the same summary line. Comparing raw offsets treated that mixed
    summary as a clean pass; a `passed` match only clears an earlier failure
    when no real failure appears on or after that summary line.
    """
    fail = [m for m in _FAIL.finditer(text) if _is_real_failure(text, m)]
    passed = [m for m in _PASS.finditer(text)
              if not _LISTING_LINE.match(text[text.rfind("\n", 0, m.start()) + 1 : m.end()])]
    if fail:
        if not passed:
            return "fail"
        last_pass_line_start = text.rfind("\n", 0, passed[-1].start()) + 1
        if fail[-1].start() >= last_pass_line_start:
            return "fail"
        return "pass"
    if passed:
        return "pass"
    return None


def failure_persisted(messages: list[Any] | None) -> bool:
    """A failure the assistant already answered, and a later tool result still failed.

    Two failing tools in the same turn are one attempt. Opus is for the next
    turn, after that attempt did not clear it.
    """
    saw_failure = False
    answered = False
    names = _tool_call_info(messages)
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "assistant" and saw_failure:
            answered = True
            continue
        if role != "tool" or _is_inspection_tool(message, names):
            continue
        verdict = _tool_verdict(_text(message.get("content")))
        if verdict == "fail":
            if answered:
                return True
            saw_failure = True
        elif verdict == "pass":
            saw_failure = False
            answered = False
    return False


def tool_failure_signal(messages: list[Any] | None, window: int | None = None) -> bool:
    """Is there a live failure in this episode's recent tool output?

    `window` limits how many of the most recent tool results count. A failure
    ten tool calls ago is history, not the current state, and letting it persist
    kept whole turns pinned to the strong tier.
    """
    names = _tool_call_info(messages)
    tools = [
        m for m in (messages or [])
        if isinstance(m, dict) and m.get("role") == "tool" and not _is_inspection_tool(m, names)
    ]
    if window is not None:
        tools = tools[-window:]
    for message in reversed(tools):
        verdict = _tool_verdict(_text(message.get("content")))
        if verdict == "fail":
            return True
        if verdict == "pass":
            return False  # most recent verdict is success
    return False


def streak_position(messages: list[Any] | None) -> int:
    """Consecutive verified failures in this episode, counted once per assistant action.

    Two failing tools answered by one assistant message are one failed attempt.
    Inspection output never counts. A clean passing action resets the consecutive
    streak to 0 (2026-11-15: without reset, 41 turns after `7 passed` stayed
    pinned at streak 9-11 and tripped `streak p90 > 8` across the whole window).
    """
    names = _tool_call_info(messages)
    streak = 0
    pending_action = False
    turn_failed = False
    turn_passed = False

    def flush() -> None:
        nonlocal streak, pending_action, turn_failed, turn_passed
        if not pending_action:
            return
        if turn_failed:
            streak += 1
        elif turn_passed:
            streak = 0
        pending_action = False
        turn_failed = False
        turn_passed = False

    for message in current_episode_messages(messages):
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "assistant":
            flush()
            pending_action = True
            continue
        if role != "tool" or _is_inspection_tool(message, names):
            continue
        verdict = _tool_verdict(_text(message.get("content")))
        if verdict == "fail":
            turn_failed = True
        elif verdict == "pass":
            turn_passed = True
    flush()
    return streak


def label_from_messages(messages: list[Any] | None, status: int | None) -> tuple[str, float, str]:
    if status is not None and status >= 400:
        return "infra", 1.0, f"status {status}"
    latest: tuple[str, float, str] | None = None
    names = _tool_call_info(messages)
    for message in messages or []:
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        if _is_inspection_tool(message, names):
            continue
        verdict = _tool_verdict(_text(message.get("content")))
        if verdict == "fail":
            latest = ("fail", 0.85, "tool result reports failure")
        elif verdict == "pass":
            latest = ("pass", 0.75, "tool result reports success")
    if latest:
        return latest
    return "unlabeled", 0.0, ""


def _recent_tool_names(messages: list[Any] | None) -> set[str]:
    names: set[str] = set()
    for msg in messages or []:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            fn = call.get("function") or {}
            name = str(fn.get("name") or call.get("name") or "").lower()
            if name:
                names.add(name.split(".")[-1])
    return names


def _prompt_chars(messages: list[Any] | None) -> int:
    return len(_text([m.get("content") if isinstance(m, dict) else "" for m in (messages or [])]))


def choose_model(
    messages: list[Any] | None,
    *,
    available: set[str],
    sticky: str | None = None,
    allowed: frozenset[str] | None = None,
) -> str:
    """Pick a real model for Auto. Never called for an explicit user pick."""
    return choose_auto(messages, available=available, sticky=sticky, allowed=allowed).model


def choose_auto(
    messages: list[Any] | None,
    *,
    available: set[str],
    sticky: str | None = None,
    allowed: frozenset[str] | None = None,
    profile: AutoProfile | None = None,
    prompt_tokens: int = 0,
) -> AutoDecision:
    candidates = tuple(sorted(available))
    profile = profile or AUTO_PROFILES[AUTO_ID]
    allowed = profile.models() if allowed is None else allowed

    def decision(model: str, reason: str) -> AutoDecision:
        return AutoDecision(model, reason, AUTO_POLICY_VERSION, candidates)

    selectable = available & allowed

    def select(tier: str, reason: str) -> AutoDecision:
        preferences = profile.tier(tier)
        for index, model in enumerate(preferences):
            if model in selectable:
                return decision(model, reason if index == 0 else reason + "_fallback")
        # Degrade to the cheapest capable model still inside this family rather
        # than crossing providers or picking whatever sorts first.
        for model in profile.spill:
            if model in selectable:
                return decision(model, reason + "_profile_fallback")
        return decision(DEFAULT_MODEL, "no_designated_model_available")

    full = messages
    messages = current_episode_messages(messages)
    blob = tool_result_text(messages)
    opening = opening_user_text(messages)
    # Failure and the opening-text regexes stay on this turn. Size does not:
    # the episode slice drops the system prompt and prior turns, so a 115k
    # transcript looked like a 240-character easy read.
    full_chars = _prompt_chars(full)
    large = prompt_tokens >= EASY_MAX_PROMPT_TOKENS or full_chars > 48_000
    # Only a *recent* failure means the work is currently hard. A stale one kept
    # entire turns on the priciest tier long after the problem was resolved.
    # A first failure stays on the workhorse. Opus is for a failure that
    # survived that attempt, or a user who already rejected the last answer.
    live_failure = tool_failure_signal(messages, FAILURE_WINDOW)
    streak = streak_position(full) if live_failure else 0
    # Policy B9 + long-context guard: on protocol-pinned profiles (`auto-gpt`, `auto-claude`),
    # escalate out of a non-advanced workhorse at 3+ verified failures (2+ above 90k tokens).
    verify_k = verify_escalate_threshold(prompt_tokens)
    if profile is not AUTO_PROFILES[AUTO_ID] and live_failure and streak >= verify_k:
        top_adv = profile.advanced[:2]
        if sticky not in top_adv:
            return select("advanced", "verification_streak_escalation")
        if streak >= verify_k + 1 and len(top_adv) >= 2 and sticky == top_adv[0] and top_adv[1] in selectable:
            return decision(top_adv[1], "verification_streak_escalation")
    # Policy B2: on a warm large prefix the failing model keeps the turn.
    warm_sticky = sticky if (sticky in selectable and prompt_tokens >= LARGE_PREFIX_TOKENS) else None
    if is_correction(opening) or (live_failure and failure_persisted(messages)):
        if warm_sticky:
            return decision(warm_sticky, "failure_or_correction_cache_retained")
        return select("advanced", "failure_or_correction")
    if live_failure:
        if warm_sticky:
            return decision(warm_sticky, "failure_first_cache_retained")
        return select("default", "failure_first")
    names = _recent_tool_names(messages)
    chars = _prompt_chars(messages)
    if large or chars > 48_000:
        if sticky and sticky in selectable and sticky != EASY_MODEL:
            return decision(sticky, "context_risk_cache_retained")
        return select("default", "context_risk")
    if in_tool_loop(messages) and sticky and sticky in selectable:
        return decision(sticky, "sticky_tool_loop")
    constraints = len(_ADVANCED_CONSTRAINT.findall(opening))
    if _ADVANCED_DIRECT.search(opening) or (
        _ADVANCED_SYSTEM.search(opening) and constraints >= 2
    ):
        return select("advanced", "advanced_complexity")
    creative_signals = int(bool(_CREATIVE_ARTIFACT.search(opening))) + int(
        bool(_CREATIVE_STYLE.search(opening))
    )
    if creative_signals >= 2 or (
        creative_signals == 1
        and re.search(r"\b(?:create|craft|compose|develop|write)\b", opening, re.I)
    ):
        return select("creative", "creative_artifact")
    if (
        sticky is None
        and not large
        and not in_tool_loop(messages)
        and not names
        and opening
        and len(opening) < 8_000
        and _AUXILIARY_PROMPT.search(opening)
    ):
        return select("easy", "auxiliary_offload")
    if (
        not large
        and opening
        and len(opening) < 8_000
        and _EASY_PROMPT.search(opening)
        and not _CHANGE_PROMPT.search(opening)
    ):
        return select("easy", "easy_read_prompt")
    if not large and names and names <= _EASY_TOOLS and chars < 16_000:
        if not (blob and _FAIL.search(blob)):
            return select("easy", "read_only_tool_loop")
    return select("default", "default")
