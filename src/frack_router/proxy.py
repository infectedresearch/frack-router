from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import time
from collections import defaultdict, deque
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import anyio
import httpx
from .live_requests import tracked, attach
from .google_catalog import select_upstream
from .google_prompt import google_system_messages

from .auto_route import (
    ADVANCED_MODEL,
    AUTO_ID,
    AUTO_PROFILES,
    CREATIVE_MODEL,
    DEFAULT_MODEL,
    EASY_MODEL,
    EFFORT_FLOOR,
    ESTIMATE_FIT_MARGIN,
    FAILURE_WINDOW,
    K_VERIFY_ESCALATE,
    LARGE_PREFIX_TOKENS,
    QUOTA_EXHAUSTED_PERCENT,
    QUOTA_PRESSURE_PERCENT,
    UNIVERSAL_TIERS,
    SessionCache,
    UniversalDecision,
    auto_candidates,
    breaker_stage,
    cache_state,
    choose_auto,
    choose_universal,
    current_episode_messages,
    effort_for,
    is_auto,
    is_correction,
    opening_user_text,
    release_target,
    streak_position,
    tool_failure_signal,
    user_episode_index,
    verify_escalate_threshold,
)
from .bandit import ModelBandit
from .turn0_classifier import Turn0Classifier
from .backends.antigravity import AntigravityAuth, AntigravityBackend, token_path
from .backends.anthropic import AnthropicBackend
from .backends.base import Backend, BackendResult
from .backends.native import complete_native
from .backends.openai_compat import OpenAICompatBackend
from .backends.responses import ResponsesBackend
from .catalog import CatalogManager, UnknownModel, get_model
from .client_identity import ClientIdentity, parse_version_gate, persist_floor
from .config import BackendSpec, ModelSpec, Settings
from .decider import DeciderClient
from .keys import ApiKey
from .metrics import Metrics
from .oauth import OauthStore
from .persistence import PersistenceRecord, PersistenceWriter, QuotaExceeded
from .quota import usd_from_usage
from .store import estimate_tokens, new_rid

log = logging.getLogger("frack_router.proxy")

# Only these client fields reach the upstream. Everything else (provider routing
# hints, vLLM chat_template/guided_* knobs, plugins, n, user, ...) is dropped.
ALLOWED_FIELDS = frozenset(
    {
        "messages",
        "stream",
        "temperature",
        "top_p",
        "max_tokens",
        "max_completion_tokens",
        "stop",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "response_format",
        "seed",
        "presence_penalty",
        "frequency_penalty",
        "reasoning",
        "reasoning_effort",
        "thinking",
        "effort",
    }
)
_ROLES = frozenset({"system", "user", "assistant", "tool", "developer"})
# Upstream quota windows can span days. We honour the signal but re-probe soon,
# so a stale verdict cannot lock a model (or its siblings) out locally.
MAX_COOLDOWN_SECONDS = 300
# Relative input $/MTok, used only to compare candidates: which of two models
# that can both do the job is cheaper. Unlisted models are treated as unknown
# rather than free, so a missing entry never looks like a bargain.
MODEL_INPUT_RATE = {
    "qwen3.8-27b": 0.0, "qwen3.5-35b": 0.0, "qwen3.8-uncensored": 0.0,
    "gpt-6-luna": 0.1, "gpt-5.6-luna": 0.2,
    "gpt-5.4-mini": 0.75, "claude-haiku-4-5": 1.0, "grok-4.3": 1.25, "grok-4.3-api": 1.25,
    "claude-sonnet-5": 2.0, "gpt-6-sol": 2.0, "gpt-6.1-sol": 2.0,
    "grok-4.7": 2.0, "grok-4.7-api": 2.0, "grok-4.6": 2.0,
    "grok-4.6-api": 2.0, "grok-4.5": 2.0, "grok-4.5-api": 2.0,
    "gpt-5.4": 2.5, "claude-sonnet-4-6": 3.0, "gpt-5.6-sol": 4.0,
    "claude-opus-5": 5.0, "claude-opus-5-5": 4.0, "claude-sonnet-4-5": 3.0,
    "gpt-6-astra": 10.0, "claude-fable-5-1": 10.0,
}


async def _record_prepaid_spend(quota, settings, spec, usage, rid) -> None:
    """Bill a prepaid key once usage is final. Streams have no usage at headers."""
    if quota is None or not spec:
        return
    backend = settings.backends.get(spec.backend)
    provider = (backend.oauth_provider if backend else "") or spec.backend
    if provider not in quota.budgets:
        return
    usd = usd_from_usage(usage)
    if usd is None:
        usd = _estimate_usd(usage, spec.id)
    if usd:
        await quota.note_spend(provider, usd, rid)


def _estimate_usd(usage: dict[str, Any] | None, model_id: str) -> float:
    """List-price fallback when an API response omits cost ticks."""
    if not isinstance(usage, dict):
        return 0.0
    prompt = float(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    completion = float(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    rate = MODEL_INPUT_RATE.get(model_id)
    if rate is None and model_id.endswith("-api"):
        rate = MODEL_INPUT_RATE.get(model_id[: -len("-api")])
    if not rate:
        return 0.0
    return (prompt * rate + completion * rate * 3) / 1_000_000


def _shadow_for_row(verdict: dict[str, Any] | None) -> dict[str, Any] | None:
    """The compact v2 verdict persisted per turn (shadow or applied)."""
    if not verdict:
        return None
    return {
        "stage": verdict.get("stage"), "rule": verdict.get("rule"),
        "model": verdict.get("model"), "effort": verdict.get("effort"),
        "sticky": verdict.get("sticky"),
        "live_failure": bool(verdict.get("live_failure")),
        "latched": list(verdict["latched"]) if verdict.get("latched") else None,
    }


def _rates_for(by_id: dict) -> dict[str, float]:
    """Known rates win. Catalog prices fill in models that shipped after the table."""
    rates = dict(MODEL_INPUT_RATE)
    for spec in by_id.values():
        if spec.id not in rates and spec.input_rate is not None:
            rates[spec.id] = spec.input_rate
    return rates


def _auto_reasoning_defaults(
    clean: dict[str, Any], spec: ModelSpec, backends: dict[str, BackendSpec],
    effort: str = EFFORT_FLOOR,
) -> str | None:
    """Set a stable effort on Codex reasoning models behind the generic Auto ID.

    The advertised Auto model cannot expose one provider's /variant options,
    so OpenCode sends no effort even when the routed model supports it. Never
    override an explicit client choice or alter an explicit model request.
    Returns the effort the router set, or None when the client chose.
    """
    backend = backends.get(spec.backend)
    if not (backend and backend.flavor == "codex" and spec.reasoning):
        return None
    if clean.get("reasoning") is not None or clean.get("reasoning_effort") is not None:
        return None
    if clean.get("effort") is not None:
        clean["reasoning_effort"] = clean.pop("effort")
        return None
    names = {name for name, _ in spec.variants}
    if effort in names:
        clean["reasoning_effort"] = effort
        return effort
    if "medium" in names:
        clean["reasoning_effort"] = "medium"
        return "medium"
    return None


def _sticky_for_session(
    state: tuple[int, str, float] | None,
    episode_index: int,
    prompt_tokens: int,
    backend_of: dict[str, str],
    now: float,
) -> str | None:
    if state is None:
        return None
    prior_episode, model, last_request = state
    if prior_episode == episode_index:
        return model
    # The next user turn in the same long session still shares its prefix.
    # Keep it only while that provider could plausibly have the cache: Codex
    # retains prefixes longer than Anthropic's five-minute ephemeral cache.
    if episode_index <= prior_episode or prompt_tokens < LARGE_PREFIX_TOKENS:
        return None
    ttl = 3600 if backend_of.get(model) == "openai" else 300
    return model if 0 <= now - last_request <= ttl else None


# A provider telling us the account is out of credits, in the several shapes
# vendors phrase it. Matched only on 402/403 so an ordinary permission error is
# not mistaken for an exhausted plan.
_CREDIT_EXHAUSTED = re.compile(
    r"run out of credits|out of credits|insufficient (?:credit|quota|balance|funds)"
    r"|no credits|quota exceeded|usage limit|subscription|billing|payment required",
    re.I,
)
# A window miss, not an outage. Same provider's larger model can still serve it.
_MODEL_UNSUPPORTED = re.compile(r"model is not supported", re.I)
_CONTEXT_OVERFLOW = re.compile(
    r"prompt is too long|maximum context length|context length|context window"
    r"|too many tokens|exceeds the context",
    re.I,
)
_REPORTED_INPUT = re.compile(
    r"prompt is too long:\s*(\d+)\s+tokens|at least\s+(\d+)\s+input tokens",
    re.I,
)


class RequestError(ValueError):
    def __init__(
        self,
        message: str,
        status: int = 400,
        code: str = "invalid_request_error",
        headers: dict[str, str] | None = None,
    ):
        super().__init__(message)
        self.status = status
        self.code = code
        self.headers = headers or {}


class RateLimitError(RequestError):
    def __init__(self, message: str, retry_after: int | None = None):
        headers = {"Retry-After": str(max(1, retry_after))} if retry_after else None
        super().__init__(message, status=429, code="rate_limit_exceeded", headers=headers)


class BackendUnavailable(RequestError):
    def __init__(self, backend: str):
        super().__init__(f"backend not configured: {backend}", status=503, code="backend_unavailable")


class RateLimiter:
    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._hits: dict[int, deque[float]] = defaultdict(deque)
        self._last_sweep = time.time()

    def allow(self, key_id: int) -> bool:
        now = time.time()
        if now - self._last_sweep > 300:
            self._last_sweep = now
            for k in [k for k, q in self._hits.items() if not q or q[-1] < now - 60]:
                del self._hits[k]
        q = self._hits[key_id]
        cutoff = now - 60
        while q and q[0] < cutoff:
            q.popleft()
        if self.per_minute > 0 and len(q) >= self.per_minute:
            return False
        q.append(now)
        return True

    def retry_after(self, key_id: int) -> int:
        q = self._hits.get(key_id)
        if not q:
            return 1
        return max(1, math.ceil(q[0] + 60 - time.time()))


def sanitize_request(body: dict[str, Any], spec: ModelSpec) -> dict[str, Any]:
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise RequestError("messages must be a non-empty list")
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise RequestError(f"messages[{i}] must be an object")
        if msg.get("role") not in _ROLES:
            raise RequestError(f"messages[{i}].role is invalid")
    tools = body.get("tools")
    if tools is not None and (not isinstance(tools, list) or any(not isinstance(t, dict) for t in tools)):
        raise RequestError("tools must be a list of objects")

    if spec.backend == "anthropic":
        controls = []
        for msg in messages:
            controls.append(msg.get("cache_control"))
            content = msg.get("content")
            if isinstance(content, list):
                controls.extend(b.get("cache_control") for b in content if isinstance(b, dict))
            controls.extend(
                c.get("cache_control") for c in (msg.get("tool_calls") or []) if isinstance(c, dict)
            )
        controls.extend(t.get("cache_control") for t in tools or [])
        controls = [control for control in controls if control is not None]
        if len(controls) > 4:
            raise RequestError("Anthropic supports at most four explicit cache breakpoints")
        for control in controls:
            if (
                not isinstance(control, dict)
                or control.get("type") != "ephemeral"
                or control.get("ttl") not in (None, "5m", "1h")
                or set(control) - {"type", "ttl"}
            ):
                raise RequestError("invalid Anthropic cache_control")

    clean: dict[str, Any] = {k: v for k, v in body.items() if k in ALLOWED_FIELDS}
    clean["messages"] = google_system_messages(messages, spec)
    template = body.get("chat_template_kwargs")
    advertised_templates = {
        json.dumps(options.get("chat_template_kwargs"), sort_keys=True)
        for _, options in spec.variants
        if "chat_template_kwargs" in options
    }
    if template is not None:
        if json.dumps(template, sort_keys=True) not in advertised_templates:
            raise RequestError("chat_template_kwargs is not an advertised model variant")
        clean["chat_template_kwargs"] = template
    clean["stream"] = bool(body.get("stream"))

    requested = clean.pop("max_completion_tokens", None)
    requested = clean.get("max_tokens", requested)
    try:
        requested = int(requested) if requested is not None else spec.output
    except (TypeError, ValueError):
        requested = spec.output
    clean["max_tokens"] = max(1, min(requested, spec.output))

    prompt_est = estimate_tokens(json.dumps(messages, ensure_ascii=False))
    if prompt_est > int(spec.context * 1.25):
        raise RequestError(
            f"prompt too large for {spec.id} (~{prompt_est} tokens, limit {spec.context})",
            status=400,
            code="context_length_exceeded",
        )
    return clean


def prompt_tokens(request: Any) -> int:
    """Estimate all upstream input, including tools and generation options."""
    if not request:
        return 0
    return estimate_tokens(json.dumps(request, ensure_ascii=False))


def sanitize_native(body: dict[str, Any], spec: ModelSpec, protocol: str) -> dict[str, Any]:
    if protocol == "responses":
        if not isinstance(body.get("input"), (str, list)) or not body["input"]:
            raise RequestError("input must be a non-empty string or list")
        if body.get("background") or body.get("previous_response_id") or body.get("conversation"):
            raise RequestError("native proxy requires foreground, stateless input replay")
        if body.get("include") is not None and (
            not isinstance(body["include"], list)
            or any(not isinstance(item, str) for item in body["include"])
        ):
            raise RequestError("include must be a list of strings")
        cap = body.get("max_output_tokens", spec.output)
    else:
        if not isinstance(body.get("messages"), list) or not body["messages"]:
            raise RequestError("messages must be a non-empty list")
        cap = body.get("max_tokens", spec.output)
    try:
        cap = int(cap)
    except (ValueError, TypeError, OverflowError):
        raise RequestError("output token limit must be an integer") from None
    if cap <= 0:
        raise RequestError("output token limit must be positive")
    if prompt_tokens(body) > int(spec.context * 1.25):
        raise RequestError("prompt exceeds model context", code="context_length_exceeded")
    clean = dict(body)
    clean["stream"] = bool(body.get("stream"))
    clamped = min(cap, spec.output)
    clean["max_tokens"] = clamped
    if protocol == "responses":
        clean["max_output_tokens"] = clamped
    return clean


def request_trigger(body: dict[str, Any]) -> str:
    messages = body.get("messages", body.get("input"))
    if isinstance(messages, str):
        return "user"
    if not isinstance(messages, list) or not messages or not isinstance(messages[-1], dict):
        return "unknown"
    last = messages[-1]
    if last.get("role") == "tool" or last.get("type") == "function_call_output":
        return "tool_continuation"
    content = last.get("content")
    if isinstance(content, list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
        return "tool_continuation"
    return "user" if last.get("role") == "user" else "continuation"


def _token_count(value: Any, fallback: int) -> int:
    try:
        return max(0, int(value)) if value is not None else fallback
    except (TypeError, ValueError, OverflowError):
        return fallback


def openai_error(message: str, code: str = "invalid_request_error") -> dict[str, Any]:
    return {"error": {"message": message, "type": code, "code": code}}


class CacheGuard:
    """Trip before a caching regression can burn a plan silently.

    A provider-agnostic interface can lose prompt caching without any error:
    every request still succeeds, just at full price. This watches provider-
    reported cache reads on repeated large prompts and stops the session once
    the evidence is unambiguous, because a hard stop is far cheaper than an
    unnoticed 10x burn.
    """

    def __init__(self, *, min_prompt_tokens: int, consecutive: int,
                  wasted_tokens: int, block: bool):
        self.min_prompt_tokens = min_prompt_tokens
        self.consecutive = consecutive
        self.wasted_tokens = wasted_tokens
        self.block = block
        self._misses: dict[str, int] = {}
        self._wasted: dict[str, int] = {}
        self._real_hit: dict[str, float] = {}
        self._last: dict[str, tuple[str, int, float]] = {}
        self.tripped: dict[str, dict[str, Any]] = {}
        # Unmetered backends are watched so /healthz can show the miss, but a
        # local box has no plan to burn and must never halt a session.
        self.watched: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _key(session: str | None, backend: str) -> str:
        return f"{backend}:{session or '-'}"

    def observe(self, *, session: str | None, backend: str, model: str,
                prompt_tokens: int, cached_tokens: int, cache_write_tokens: int = 0,
                metered: bool = True, observed_at: float | None = None,
                usage_reported: bool = True) -> dict[str, Any] | None:
        """Record one completed request. Returns trip details when it trips.

        Unmetered backends are still recorded (so a local cache miss is visible)
        but never trip: there is no plan to protect.
        """
        # A request the provider never billed reports no usage at all: a
        # mid-stream "Overloaded"/"Internal server error" arrives after a 200
        # header, so prompt_tokens is only our own estimate and the cache
        # fields are absent rather than zero. "Unmeasured" is not "uncached" —
        # counting three such failures halted a session whose prefix was
        # provably 99.7% cached eighteen seconds earlier. Leave all state
        # untouched so a real regression streak is neither started nor reset.
        if not usage_reported:
            return None
        key = self._key(session, backend)
        now = time.time() if observed_at is None else observed_at
        previous = self._last.get(key)
        # A new model, a compacted prompt, or an expired prefix is a cold
        # start, not the next failed cache read of the same prefix.
        if previous and (previous[0] != model or now - previous[2] > 300
                         or prompt_tokens < previous[1] * 0.8):
            self._misses.pop(key, None)
            self._wasted.pop(key, None)
            self._real_hit.pop(key, None)
            self.tripped.pop(key, None)
            self.watched.pop(key, None)
        self._last[key] = (model, prompt_tokens, now)
        if prompt_tokens < self.min_prompt_tokens:
            self._misses.pop(key, None)
            self._wasted.pop(key, None)
            return None
        # Cache creation is evidence that prefix caching works. Anthropic
        # reports those tokens separately from reads: treating a 468k cache
        # write as 468k *uncached* tokens falsely halted a healthy session.
        if cached_tokens >= 1024 or cache_write_tokens >= 1024:
            self._real_hit[key] = now
            self._misses.pop(key, None)
            self._wasted.pop(key, None)
            self.tripped.pop(key, None)
            self.watched.pop(key, None)
            return None
        if cached_tokens > 0 or cache_write_tokens > 0:
            return None
        last_hit = self._real_hit.get(key)
        if last_hit is not None and now - last_hit <= 900:
            return None
        misses = self._misses.get(key, 0) + 1
        wasted = self._wasted.get(key, 0) + max(0, prompt_tokens - cached_tokens - cache_write_tokens)
        self._misses[key] = misses
        self._wasted[key] = wasted
        if misses < self.consecutive or wasted < self.wasted_tokens:
            return None
        record = {
            "backend": backend, "model": model, "session": session,
            "consecutive_uncached": misses, "wasted_input_tokens": wasted,
            "at": now, "metered": metered,
        }
        if not metered:
            self.watched[key] = record
            return None
        if key not in self.tripped:
            self.tripped[key] = record
            return record
        return None

    def check(self, session: str | None, backend: str, *,
              metered: bool = True, model: str | None = None) -> dict[str, Any] | None:
        if not self.block or not metered:
            return None
        key = self._key(session, backend)
        trip = self.tripped.get(key)
        age = time.time() - float(trip.get("at") or 0) if trip else 0
        if trip and float(trip.get("at") or 0) > 1_000_000_000 and age > 600:
            self.tripped.pop(key, None)
            self._misses.pop(key, None)
            self._wasted.pop(key, None)
            return None
        return trip if trip and (model is None or trip["model"] == model) else None

    def status(self) -> dict[str, Any]:
        return {
            "blocking": self.block,
            "tripped": list(self.tripped.values()),
            "watched": list(self.watched.values()),
        }


class Router:
    def __init__(
        self,
        settings: Settings,
        conn,
        client: httpx.AsyncClient,
        catalog: CatalogManager,
        persistence: PersistenceWriter,
        oauth: OauthStore | None = None,
        metrics: Metrics | None = None,
        quota: Any = None,
        identity: ClientIdentity | None = None,
        decider: DeciderClient | None = None,
    ):
        self.settings = settings
        self.conn = conn
        self.identity = identity or ClientIdentity(
            claude_version=settings.claude_version,
            grok_version=settings.grok_version,
            opencode_version=settings.opencode_version,
        )
        self.client = client
        self.catalog = catalog
        self.persistence = persistence
        self.oauth = oauth
        self.metrics = metrics
        self.quota = quota
        self.decider = decider
        self.limiter = RateLimiter(settings.requests_per_minute)
        self.cache_guard = CacheGuard(
            min_prompt_tokens=settings.cache_guard_min_prompt_tokens,
            consecutive=settings.cache_guard_consecutive,
            wasted_tokens=settings.cache_guard_wasted_tokens,
            block=settings.cache_guard_block,
        )
        self._session_route: dict[str, tuple[int, str, float]] = {}
        # Policy v2 per-session cache record (B5 input). Lost on restart, which
        # makes every session COLD once: a fresh ladder decision, the safe side.
        self._session_cache: dict[str, SessionCache] = {}
        self._policy_stage: tuple[str, float] = ("", 0.0)
        data_dir = Path(settings.data_dir)
        self.turn0 = Turn0Classifier.load(data_dir / "turn0-model.json")
        self.bandit = ModelBandit(data_dir / "bandit-state.json")
        # (backend, model|None) -> (until, status). model=None gates the provider.
        self._cooldowns: dict[tuple[str, str | None], tuple[float, int]] = {}
        self.backends: dict[str, Backend] = {}
        self.antigravity = AntigravityAuth(token_path(), client)
        for name, spec in settings.backends.items():
            if spec.type == "anthropic":
                self.backends[name] = AnthropicBackend(spec, client, oauth=oauth, identity=self.identity)
            elif spec.type == "custom":
                from .adapters import load_adapter
                self.backends[name] = load_adapter(spec.flavor, spec, client)
            elif spec.type == "responses":
                self.backends[name] = ResponsesBackend(spec, client, oauth=oauth, identity=self.identity)
            elif spec.type == "antigravity":
                self.backends[name] = AntigravityBackend(spec, client, self.antigravity)
            else:
                self.backends[name] = OpenAICompatBackend(spec, client)

    def _backend_metered(self, name: str) -> bool:
        spec = self.settings.backends.get(name)
        return True if spec is None else spec.metered

    def _backend_ready(self, name: str) -> bool:
        spec = self.settings.backends.get(name)
        if not spec:
            return False
        if spec.type == "antigravity":
            return self.antigravity.has()
        if spec.auth == "oauth":
            provider = spec.oauth_provider or name
            return bool(self.oauth and self.oauth.has(provider))
        return bool(spec.api_key) or spec.base_url.startswith("http://")

    def _cooldown_remaining(self, backend: str, model: str | None = None) -> tuple[int, int]:
        """Seconds left plus the status that caused it, for the narrowest scope."""
        now = time.time()
        best = (0.0, 0)
        for scope in ((backend, None), (backend, model) if model else None):
            if scope is None:
                continue
            until, status = self._cooldowns.get(scope, (0.0, 0))
            if until > now and until > best[0]:
                best = (until, status)
        return (max(0, math.ceil(best[0] - now)), best[1])

    def _backend_available_for_auto(self, name: str, model: str | None = None) -> bool:
        return self._backend_ready(name) and not self._cooldown_remaining(name, model)[0]

    def _refresh_catalog_soon(self) -> None:
        """A Google 404 means the account's model list changed (e.g. a plan
        upgrade unlocked a model). Refresh now instead of waiting up to 30 min;
        at most once a minute so a bad id cannot storm the discovery endpoint."""
        now = time.monotonic()
        if now - getattr(self, "_catalog_refresh_at", -1e9) < 60:
            return
        self._catalog_refresh_at = now
        task = asyncio.create_task(self.catalog.refresh())
        task.add_done_callback(lambda t: t.cancelled() or t.exception())

    @staticmethod
    def _credit_exhausted(result: BackendResult) -> bool:
        """A plan/credit refusal that a retry cannot fix.

        Providers without a quota endpoint (xAI) only tell us they are spent by
        refusing a request, and they do it with 402/403 rather than 429. Without
        recognising that we would keep routing every Auto turn straight back
        into the same dead provider.
        """
        if result.status == 402:
            return True
        if result.status != 403:
            return False
        haystack = f"{result.error or ''} {json.dumps(result.json_body or {})}"
        return bool(_CREDIT_EXHAUSTED.search(haystack))

    @classmethod
    def _retryable(cls, result: BackendResult) -> bool:
        return result.status == 429 or result.status >= 500 or cls._credit_exhausted(result)

    @staticmethod
    def _model_overloaded(result: BackendResult) -> bool:
        """True for a model-capacity failure, including errors after a 200 header."""
        if result.status not in (200, 429, 502, 503, 529):
            return False
        haystack = f"{result.error or ''} {json.dumps(result.json_body or {})}".lower()
        return "overloaded" in haystack or "overloaded_error" in haystack

    @classmethod
    def _model_unsupported(cls, result: BackendResult) -> bool:
        if result.status != 400:
            return False
        haystack = f"{result.error or ''} {json.dumps(result.json_body or {})}"
        return bool(_MODEL_UNSUPPORTED.search(haystack))

    @classmethod
    def _context_overflow(cls, result: BackendResult) -> bool:
        if result.status != 400:
            return False
        haystack = f"{result.error or ''} {json.dumps(result.json_body or {})}"
        return bool(_CONTEXT_OVERFLOW.search(haystack))

    @staticmethod
    def _reported_input_tokens(result: BackendResult) -> int | None:
        haystack = f"{result.error or ''} {json.dumps(result.json_body or {})}"
        match = _REPORTED_INPUT.search(haystack)
        if not match:
            return None
        raw = next(group for group in match.groups() if group)
        try:
            return int(raw)
        except ValueError:
            return None

    def _supported_alternate(self, failed, ctx: dict[str, Any], protocol: str):
        """Next ladder pick after a model the account refuses, same turn."""
        available = set(ctx["available"]) - {failed.id}
        if not available:
            return None
        decision = choose_universal(
            ctx["messages"],
            available=available,
            sticky=ctx.get("sticky"),
            utilization=ctx.get("utilization"),
            provider_of=ctx.get("provider_of"),
            context_of=ctx.get("context_of"),
            prompt_tokens=ctx.get("prompt_tokens") or 0,
            rate_of=ctx.get("rate_of"),
            output_tokens=ctx.get("output_tokens") or 0,
            output_of=ctx.get("output_of"),
            estimated=True,
        )
        if decision.model == failed.id or decision.model not in available:
            return None
        spec = get_model(self.catalog.snapshot, decision.model)
        if protocol != "chat" and self.backends[spec.backend].spec.type != protocol:
            return None
        return spec

    @staticmethod
    def _queue_retry(specs: list, index: int, retry):
        """Put `retry` next while keeping the untried tail.

        Replacing the tail (`specs[:index] + [retry]`) threw away the
        already-planned cross-provider alternate, so a second failure became
        the user's error even with a healthy provider queued behind it.
        """
        tail = [s for s in specs[index:] if s.id != retry.id]
        return specs[:index] + [retry] + tail

    def _larger_context_spec(self, failed, result: BackendResult, ctx: dict[str, Any]):
        """Cheapest model whose window can hold a prompt the last model rejected."""
        catalog = {m.id: m for m in self.catalog.snapshot.models}
        reported = self._reported_input_tokens(result)
        need = reported or int(ctx.get("prompt_tokens") or 0)
        reserve = int(ctx.get("output_tokens") or 0)
        # A bigger window is no use on a spent plan: picking one purely by
        # price answered a 429 while a healthy provider could have held the
        # prompt. Quota is measured, so honour it here as the ladder does.
        utilization = ctx.get("utilization") or {}
        options = []
        for mid in ctx["available"]:
            spec = catalog.get(mid)
            if spec is None or spec.id == failed.id or spec.context <= failed.context:
                continue
            if not self._backend_available_for_auto(spec.backend, spec.id):
                continue
            if utilization.get(mid, 0.0) >= QUOTA_EXHAUSTED_PERCENT:
                continue
            if need and spec.context < need + reserve:
                continue
            options.append(spec)
        if not options:
            return None
        return min(options, key=lambda spec: (MODEL_INPUT_RATE.get(spec.id, 1e9), -spec.context))

    def _note_backend_result(self, backend: str, model: str, result: BackendResult) -> None:
        # Rate limits and capacity overloads are model-scoped. Anthropic can
        # overload Fable while Opus is answering normally; treating Fable's
        # mid-stream "Overloaded" as a provider outage blacklisted every Claude
        # model for 30 seconds and surfaced "backend temporarily unavailable".
        # Generic 5xx failures still gate the whole provider.
        model_scoped = result.status == 429 or self._model_overloaded(result)
        scope = (backend, model) if model_scoped else (backend, None)
        if not self._retryable(result):
            # A real answer means the earlier refusal is stale. Drop the gate
            # now; waiting out the cap would keep routing around a live model.
            for key in ((backend, model), (backend, None)):
                self._cooldowns.pop(key, None)
            return
        delay = 30
        raw = result.headers.get("retry-after") or result.headers.get("Retry-After")
        try:
            if raw:
                try:
                    seconds = float(raw)
                except ValueError:
                    seconds = parsedate_to_datetime(raw).timestamp() - time.time()
                delay = math.ceil(seconds)
            elif result.headers.get("retry-after-ms"):
                delay = math.ceil(float(result.headers["retry-after-ms"]) / 1000)
        except (TypeError, ValueError, OverflowError):
            pass
        # Providers report multi-day quota windows. Treat that as advice, not a
        # local blackout: cap the gate so we re-probe instead of trusting a
        # stale verdict for days.
        delay = max(1, min(MAX_COOLDOWN_SECONDS, delay))
        previous, _ = self._cooldowns.get(scope, (0.0, 0))
        self._cooldowns[scope] = (max(previous, time.time() + delay), result.status)
        if self.metrics:
            reason = "rate_limit" if result.status == 429 else "server_error"
            self.metrics.inc(
                "frack_backend_cooldowns_total",
                backend=backend,
                model=model if result.status == 429 else "",
                reason=reason,
            )

    async def auto_policy_stage(self) -> str:
        """`shadow` records what v2 would do; `active` applies B3/B4/B5.

        B1/B2/B7 are unconditional (they remove an action). Read from
        router_settings so the stage can change without a restart.
        """
        stage, read_at = self._policy_stage
        now = time.time()
        if stage and now - read_at < 30:
            return stage
        value = os.environ.get("FRACK_AUTO_POLICY_V2", "shadow")
        try:
            cursor = await self.conn.execute(
                "SELECT value FROM router_settings WHERE key='auto_policy_v2'"
            )
            row = await cursor.fetchone()
            if row and row[0] in ("shadow", "active"):
                value = row[0]
        except Exception:
            log.debug("auto_policy_v2 setting unreadable; using %s", value)
        if value not in ("shadow", "active"):
            value = "shadow"
        self._policy_stage = (value, now)
        return value

    def _policy_v2(
        self,
        *,
        session_key: str,
        sticky: str | None,
        decision: UniversalDecision,
        messages: list[Any],
        prompt_estimate: int,
        episode_index: int,
        provider_of: dict[str, str],
        utilization: dict[str, float],
        context_of: dict[str, int],
        output_of: dict[str, int],
        requested_output: int,
        rate_of: dict[str, float],
        available: set[str],
        now: float,
    ) -> dict[str, Any]:
        """What policy v2 (B3/B4/B5) would do this turn, from one in-memory record.

        Pure bookkeeping: no upstream calls. The caller applies the verdict
        only when the stage is `active`.
        """
        prev = self._session_cache.get(session_key) if session_key else None
        episode = current_episode_messages(messages)
        streak = streak_position(messages)
        live = tool_failure_signal(episode, FAILURE_WINDOW)
        last_role = next((m.get("role") for m in reversed(messages) if isinstance(m, dict)), None)
        boundary = last_role == "user"
        correction = is_correction(opening_user_text(messages)) if boundary else False
        provider = provider_of.get(sticky or decision.model, "")
        state = cache_state(prev, now, prompt_estimate, provider)
        reason = decision.reason.replace("_cache_retained", "")
        failure = reason in ("failure_first", "failure_or_correction")

        def fits(model: str) -> bool:
            limit = context_of.get(model)
            if not limit:
                return True
            cap = max(0, output_of.get(model, 0))
            reserved = min(requested_output, cap) if requested_output and cap else (requested_output or cap)
            return prompt_estimate * ESTIMATE_FIT_MARGIN + reserved < limit

        def usable(model: str) -> bool:
            return (model in available and utilization.get(model, 0.0) < QUOTA_PRESSURE_PERCENT
                    and fits(model))

        workhorses = tuple(m for m in dict(UNIVERSAL_TIERS)["workhorse"] if usable(m))
        prev_failures = prev.failures_by_episode.get(episode_index - 1, 0) if prev else 0
        turns = prev.turns if prev else 0
        latched = prev.breaker if prev and prev.episode_index == episode_index else None
        effort = effort_for(provider, reason, state == "COLD", streak, live)
        verdict: dict[str, Any] = {
            "cache_state": state, "streak": streak, "live_failure": live,
            "effort": effort, "rule": None, "model": decision.model, "latched": latched,
            "sticky": sticky,
        }
        # B4 release, before anything else: a clean boundary on an expensive model.
        released = release_target(
            sticky=sticky, rate_of=rate_of, usable_workhorses=workhorses,
            session_turns=turns, failures_prev_episode=prev_failures,
            failures_this_episode=streak, is_boundary=boundary, correction=correction,
        )
        if released:
            verdict.update(rule="release_to_workhorse", model=released, effort=EFFORT_FLOOR)
            return verdict
        # B5 cold: a clean cold turn re-runs the ladder without a sticky.
        if state == "COLD" and sticky and streak == 0 and workhorses:
            if failure or reason.startswith("context_risk") or reason == "default":
                verdict.update(rule="cold_fresh_ladder", model=workhorses[0], effort=EFFORT_FLOOR)
                return verdict
        if state == "COLD" and sticky and streak >= 1:
            verdict.update(rule="cold_keep_model", model=sticky, effort=effort)
            return verdict
        # B3 breaker + B9 verification-streak escalation on a warm failure streak.
        if failure and sticky and prompt_estimate >= LARGE_PREFIX_TOKENS:
            stage = breaker_stage(streak, latched)
            if stage == "model_jump":
                # Prefer a genuine strong-tier model (rate >= 3.5) on another provider
                # so the breaker does not merely hop between two $2 workhorses.
                others = sorted(
                    {m for tier in ("strong", "workhorse") for m in dict(UNIVERSAL_TIERS)[tier]
                     if usable(m) and provider_of.get(m) and provider_of.get(m) != provider},
                    key=lambda m: (0 if rate_of.get(m, 0.0) >= 3.5 else 1, rate_of.get(m, float("inf")), m),
                )
                if others:
                    verdict.update(rule="breaker_model_jump", model=others[0], effort=EFFORT_FLOOR,
                                   latched=("model_jump", streak))
                    return verdict
                stage = "effort_high"
            if stage == "effort_high":
                verdict.update(rule="breaker_effort_high", model=sticky, effort="high",
                               latched=latched or ("effort_high", streak))
                return verdict
            # B9 + long-context guard: at 3+ consecutive verified failures (2+ above 90k
            # tokens) on a non-strong workhorse, escalate once to a strong/frontier model.
            if streak >= verify_escalate_threshold(prompt_estimate) and not latched and rate_of.get(sticky, 0.0) < 3.5:
                upgraded = sorted(
                    {m for tier in ("strong", "frontier") for m in dict(UNIVERSAL_TIERS)[tier]
                     if usable(m) and rate_of.get(m, 0.0) >= 3.5},
                    key=lambda m: (0 if provider_of.get(m) == provider else 1, rate_of.get(m, float("inf")), m),
                )
                if upgraded:
                    verdict.update(rule="verification_streak_escalation", model=upgraded[0],
                                   effort=EFFORT_FLOOR, latched=("verify_escalate", streak))
                    return verdict
        return verdict

    def _remember_session(
        self, session_key: str, *, model: str, effort: str, prompt_estimate: int,
        episode_index: int, streak: int, latched: tuple[str, int] | None, now: float,
    ) -> None:
        prev = self._session_cache.get(session_key)
        failures = dict(prev.failures_by_episode) if prev else {}
        failures[episode_index] = max(failures.get(episode_index, 0), streak)
        failures = {k: v for k, v in failures.items() if k >= episode_index - 1}
        keep_latch = latched if (streak > 0 and (prev is None or prev.episode_index == episode_index or latched)) else None
        self._session_cache[session_key] = SessionCache(
            model=model, effort=effort, prompt_tokens=prompt_estimate, cached_tokens=0,
            ts=now, episode_index=episode_index, turns=(prev.turns if prev else 0) + 1,
            failures_by_episode=failures,
            breaker=keep_latch,
        )
        if len(self._session_cache) > 10_000:
            self._session_cache.pop(next(iter(self._session_cache)))

    def routing_status(self) -> dict[str, Any]:
        now = time.time()
        self._cooldowns = {
            scope: value for scope, value in self._cooldowns.items() if value[0] > now
        }
        return {
            "policy": "auto",
            "decider_shadow": {
                "enabled": self.decider is not None,
                "cached_episodes": self.decider.cache_size if self.decider is not None else 0,
            },
            "cache_guard": self.cache_guard.status(),
            "cooldowns": {
                (backend if model is None else f"{backend}/{model}"): {
                    "retry_after": max(1, math.ceil(until - now)),
                    "status": status,
                    "scope": "backend" if model is None else "model",
                }
                for (backend, model), (until, status) in sorted(
                    self._cooldowns.items(), key=lambda item: (item[0][0], item[0][1] or "")
                )
            },
        }

    def _check_rate_limit(self, key: ApiKey) -> None:
        if not self.limiter.allow(key.id):
            raise RateLimitError(
                "rate limit exceeded (requests per minute)",
                self.limiter.retry_after(key.id),
            )

    @tracked
    async def complete(
        self,
        key: ApiKey,
        body: dict[str, Any],
        *,
        client_ip: str | None = None,
        user_agent: str | None = None,
        client_headers: dict[str, str] | None = None,
        protocol: str = "chat",
    ) -> tuple[BackendResult, dict]:
        model_id = str(body.get("model") or "")
        requested_model = model_id
        auto_request = is_auto(model_id)
        route_tier: str | None = None
        route_degraded = False
        route_effort: str | None = None
        policy_v2: dict[str, Any] | None = None
        universal_ctx: dict[str, Any] | None = None
        if protocol != "chat" and model_id == AUTO_ID:
            raise RequestError(
                "native endpoints need a protocol-pinned model "
                "(use an explicit model, auto-gpt, or auto-claude)"
            )
        route_reason = "explicit_model"
        route_policy_version = None
        route_candidates: tuple[str, ...] = ()
        decider_shadow: dict[str, Any] | None = None
        try:
            if auto_request:
                if key.models is not None and model_id not in key.models:
                    raise RequestError(f"this key cannot use {model_id}", status=403, code="model_forbidden")
                auto_profile = AUTO_PROFILES[model_id]
                profile = auto_candidates(model_id)
                available = {
                    model.id
                    for model in self.catalog.snapshot.models
                    if not is_auto(model.id)
                    and (model_id == AUTO_ID or model.id in profile)
                    and not model.admin_only
                    and model.manual_owner is None
                    and self._backend_available_for_auto(model.backend, model.id)
                }
                if not available:
                    raise RequestError(
                        "all Auto backends are temporarily unavailable",
                        status=503,
                        code="backend_unavailable",
                    )
                session_id = (client_headers or {}).get("x-session-id")
                # The Responses wire carries the turns in `input`, not
                # `messages`. Reading only `messages` left Auto estimating ~1
                # token for a huge native request, so the fit check always
                # passed and a long prompt could land on a small window.
                messages = body.get("messages") if isinstance(body.get("messages"), list) else []
                if not messages and isinstance(body.get("input"), list):
                    messages = body["input"]
                episode_index = user_episode_index(messages)
                session_key = f"{key.id}:{session_id}" if session_id else ""
                state = self._session_route.get(session_key)
                prompt_estimate = estimate_tokens(
                    json.dumps(messages, ensure_ascii=False)
                    if messages else str(body.get("input") or "")
                )
                sticky = _sticky_for_session(
                    state, episode_index, prompt_estimate,
                    {m.id: m.backend for m in self.catalog.snapshot.models}, time.time(),
                )
                if model_id == AUTO_ID:
                    # Universal interface: cheapest capable model on any
                    # provider that still has plan headroom.
                    by_id = {m.id: m for m in self.catalog.snapshot.models}
                    provider_of = {
                        mid: (self.settings.backends[spec.backend].oauth_provider
                              or spec.backend)
                        for mid, spec in by_id.items()
                        if spec.backend in self.settings.backends
                    }
                    utilization = {}
                    expiry_bonus = {}
                    if self.quota is not None:
                        model_providers = {m: provider_of.get(m, "") for m in available}
                        utilization = await self.quota.utilization_for(model_providers)
                        if hasattr(self.quota, "expiry_bonus_for"):
                            expiry_bonus = await self.quota.expiry_bonus_for(model_providers)
                    bandit_bonus = self.bandit.bonus_for(available) if sticky is None else {}
                    turn0_hint = (
                        self.turn0.hint(opening_user_text(messages), prompt_estimate)
                        if (sticky is None and self.turn0 is not None)
                        else None
                    )
                    context_of = {m: s.context for m, s in by_id.items()}
                    output_of = {m: s.output for m, s in by_id.items()}
                    try:
                        requested_output = int(
                            body.get("max_tokens") or body.get("max_completion_tokens") or 0
                        )
                    except (TypeError, ValueError):
                        requested_output = 0
                    requested_output = max(0, requested_output)
                    decision = choose_universal(
                        messages,
                        available=available,
                        sticky=sticky,
                        utilization=utilization,
                        provider_of=provider_of,
                        context_of=context_of,
                        prompt_tokens=prompt_estimate,
                        rate_of=_rates_for(by_id),
                        output_tokens=requested_output,
                        output_of=output_of,
                        estimated=True,
                        expiry_bonus=expiry_bonus,
                        bandit_bonus=bandit_bonus,
                        turn0_hint=turn0_hint,
                    )
                    policy_v2 = self._policy_v2(
                        session_key=session_key, sticky=sticky, decision=decision,
                        messages=messages, prompt_estimate=prompt_estimate,
                        episode_index=episode_index, provider_of=provider_of,
                        utilization=utilization, context_of=context_of,
                        output_of=output_of, requested_output=requested_output,
                        rate_of=_rates_for(by_id), available=available, now=time.time(),
                    )
                    policy_v2["stage"] = await self.auto_policy_stage()
                    if (
                        policy_v2["stage"] == "active" and policy_v2["rule"]
                        and policy_v2["model"] in available
                    ):
                        decision = UniversalDecision(
                            policy_v2["model"], policy_v2["rule"], decision.tier,
                            decision.requested_tier, decision.degraded,
                            decision.policy_version, decision.candidates,
                        )
                    route_tier = decision.tier
                    route_degraded = decision.degraded
                    # Keep the inputs so a failed attempt can re-decide across
                    # the whole ladder instead of a fixed pairwise fallback.
                    universal_ctx = {
                        "messages": messages, "available": available,
                        "sticky": sticky, "utilization": utilization,
                        "provider_of": provider_of,
                        "context_of": context_of,
                        "output_of": output_of,
                        "prompt_tokens": prompt_estimate,
                        "output_tokens": requested_output,
                        "output_of": output_of,
                        "rate_of": _rates_for(by_id),
                    }
                else:
                    pinned_available = available
                    if self.quota is not None:
                        by_id = {m.id: m for m in self.catalog.snapshot.models}
                        provider_of = {
                            mid: (self.settings.backends[spec.backend].oauth_provider
                                  or spec.backend)
                            for mid, spec in by_id.items()
                            if spec.backend in self.settings.backends
                        }
                        utilization = await self.quota.utilization_for(
                            {m: provider_of.get(m, "") for m in available}
                        )
                        with_headroom = {
                            m for m in available
                            if utilization.get(m, 0.0) < QUOTA_EXHAUSTED_PERCENT
                        }
                        if with_headroom:
                            pinned_available = with_headroom
                    decision = choose_auto(
                        messages,
                        available=pinned_available,
                        sticky=sticky,
                        allowed=profile,
                        profile=auto_profile,
                        prompt_tokens=prompt_estimate,
                    )
                if decision.model not in available:
                    raise RequestError(
                        "no designated Auto model is currently available",
                        status=503,
                        code="backend_unavailable",
                    )
                route_reason = decision.reason
                route_policy_version = decision.policy_version
                route_candidates = decision.candidates
                spec = get_model(self.catalog.snapshot, decision.model)
            else:
                spec = get_model(self.catalog.snapshot, model_id)
                route_candidates = (spec.id,)
        except UnknownModel:
            raise RequestError(f"unknown model: {model_id}", status=404, code="model_not_found")
        if key.models is not None and spec.id not in key.models and not auto_request:
            raise RequestError(f"this key cannot use {spec.id}", status=403, code="model_forbidden")
        if spec.admin_only and not key.is_admin:
            raise RequestError(f"this key cannot use {spec.id}", status=403, code="model_forbidden")
        if spec.manual_owner is not None and (auto_request or key.auth_user_id != spec.manual_owner):
            raise RequestError(f"this key cannot use {spec.id}", status=403, code="model_forbidden")
        backend = self.backends.get(spec.backend)
        if backend is None or not self._backend_ready(spec.backend):
            raise BackendUnavailable(spec.backend)
        if protocol != "chat" and backend.spec.type != protocol:
            raise RequestError(f"model {spec.id} does not support the {protocol} endpoint")
        if not auto_request:
            retry_after, cooldown_status = self._cooldown_remaining(spec.backend, spec.id)
            if retry_after:
                if self.metrics:
                    self.metrics.inc(
                        "frack_backend_cooldown_rejections_total",
                        backend=spec.backend,
                        model=spec.id,
                    )
                if cooldown_status == 429:
                    raise RateLimitError(
                        f"{spec.id} was rate limited upstream; retrying shortly", retry_after
                    )
                raise RequestError(
                    f"backend temporarily unavailable: {spec.backend}",
                    status=503,
                    code="backend_unavailable",
                    headers={"Retry-After": str(retry_after)},
                )
        tripped = self.cache_guard.check(
            (client_headers or {}).get("x-session-id"), spec.backend,
            metered=self._backend_metered(spec.backend), model=spec.id,
        )
        if tripped:
            raise RequestError(
                f"halted: {tripped['consecutive_uncached']} consecutive uncached requests on "
                f"{spec.backend} wasted ~{tripped['wasted_input_tokens']:,} input tokens. "
                "Prompt caching is not working for this session, so continuing would burn the "
                "plan at full price. Start a new session or restart the router once fixed.",
                status=503,
                code="cache_regression_halt",
            )
        clean = sanitize_request(body, spec) if protocol == "chat" else sanitize_native(body, spec, protocol)
        try:
            select_upstream(spec, clean)
        except ValueError as exc:
            raise RequestError(str(exc)) from exc
        for k, v in spec.extra:
            clean.setdefault(k, v)
        if auto_request and protocol == "chat":
            wanted_effort = EFFORT_FLOOR
            if policy_v2 and policy_v2.get("stage") == "active":
                wanted_effort = policy_v2.get("effort") or EFFORT_FLOOR
            route_effort = _auto_reasoning_defaults(
                clean, spec, self.settings.backends, wanted_effort
            )
        self._check_rate_limit(key)
        stream = clean["stream"]
        rid = new_rid()
        projected = prompt_tokens(clean)
        try:
            clean["max_tokens"] = await self.persistence.reserve(
                rid=rid,
                key_id=key.id,
                prompt_tokens=projected,
                max_completion_tokens=clean["max_tokens"],
                default_key_cap=self.settings.default_daily_token_cap,
                default_global_cap=self.settings.global_daily_token_cap,
            )
        except QuotaExceeded as exc:
            seconds_to_midnight = max(1, math.ceil(86400 - (time.time() % 86400)))
            if exc.scope == "global":
                message = "router daily token budget would be exceeded by this turn"
            else:
                message = (
                    f"this turn needs ~{projected} prompt tokens but only {exc.remaining} remain "
                    "in today's cap for this key"
                )
            raise RateLimitError(message, seconds_to_midnight) from exc
        started = time.time()
        meta = {
            "rid": rid,
            "spec": spec,
            "stream": stream,
            "started": started,
            "key": key,
            "request": clean,
            "inbound": body,
            "client_ip": client_ip,
            "user_agent": user_agent,
            "session_id": (client_headers or {}).get("x-session-id"),
            "session_affinity": (client_headers or {}).get("x-session-affinity"),
            "requested_model": requested_model,
            "route_reason": route_reason,
            "route_policy_version": route_policy_version,
            "route_candidates": route_candidates,
            "route_tier": route_tier,
            "route_degraded": route_degraded,
            "route_effort": route_effort,
            "route_policy_v2": policy_v2,
            "route_attempts": [],
            "decider_shadow": decider_shadow,
            "episode_index": episode_index if auto_request else 0,
        }
        attach(meta)
        if self.decider is not None and model_id == AUTO_ID:
            meta["decider_task"] = asyncio.create_task(
                self.decider.tier_for_episode(
                    session_key or rid,
                    episode_index,
                    opening_user_text(messages),
                )
            )
        specs = [spec]
        if universal_ctx is not None:
            # Re-run the ladder without the primary pick so a dead provider
            # fails over to the next best model anywhere, in the same turn.
            # Exclude the whole failing backend, not just the model: these
            # failures (outage, credits, rate limit) are provider-wide.
            catalog_models = {m.id: m for m in self.catalog.snapshot.models}
            elsewhere = {
                mid for mid in universal_ctx["available"]
                if mid in catalog_models and catalog_models[mid].backend != spec.backend
            }
            alternate = choose_universal(
                universal_ctx["messages"],
                available=elsewhere,
                sticky=universal_ctx["sticky"],
                utilization=universal_ctx["utilization"],
                provider_of=universal_ctx["provider_of"],
                context_of=universal_ctx.get("context_of"),
                prompt_tokens=universal_ctx.get("prompt_tokens") or 0,
                rate_of=universal_ctx.get("rate_of"),
                output_tokens=universal_ctx.get("output_tokens") or 0,
                output_of=universal_ctx.get("output_of"),
                estimated=True,
            )
            if alternate.model != spec.id and alternate.model in universal_ctx["available"]:
                alt_spec = get_model(self.catalog.snapshot, alternate.model)
                if protocol == "chat" or self.backends[alt_spec.backend].spec.type == protocol:
                    specs.append(alt_spec)
        elif auto_request:
            fallback_map = {
                EASY_MODEL: DEFAULT_MODEL,
                DEFAULT_MODEL: CREATIVE_MODEL,
                CREATIVE_MODEL: DEFAULT_MODEL,
                ADVANCED_MODEL: CREATIVE_MODEL,
            }
            alternate = fallback_map.get(spec.id)
            if alternate and alternate in route_candidates:
                alt_spec = get_model(self.catalog.snapshot, alternate)
                # Never fail over across a wire protocol the client is speaking.
                same_protocol = (
                    protocol == "chat"
                    or self.backends[alt_spec.backend].spec.type == protocol
                )
                if alt_spec.backend != spec.backend and same_protocol:
                    specs.append(alt_spec)

        result: BackendResult
        reserved_output = clean["max_tokens"]
        for index, attempt_spec in enumerate(specs, start=1):
            if index > 1:
                clean = sanitize_request(body, attempt_spec)
                clean["max_tokens"] = min(clean["max_tokens"], reserved_output)
                for k, v in attempt_spec.extra:
                    clean.setdefault(k, v)
                if auto_request:
                    _auto_reasoning_defaults(clean, attempt_spec, self.settings.backends)
            backend = self.backends[attempt_spec.backend]
            upstream_id = select_upstream(attempt_spec, clean)
            attempt = {
                "attempt": index,
                "model": attempt_spec.id,
                "backend": attempt_spec.backend,
                "upstream_id": upstream_id,
                "started_at": time.time(),
                "protocol": protocol,
                "estimated_prompt_tokens": prompt_tokens(clean),
                "trigger": request_trigger(body),
            }
            parent_session = (client_headers or {}).get("x-parent-session-id")
            if parent_session:
                attempt["parent_session_id"] = parent_session
            meta["route_attempts"].append(attempt)
            attempt_started = time.monotonic()
            transport_error = False
            try:
                if protocol == "chat":
                    result = await backend.complete(
                        upstream_id,
                        clean,
                        stream=stream,
                        client_headers=client_headers,
                    )
                else:
                    native_body = dict(clean)
                    if protocol == "responses":
                        native_body["max_output_tokens"] = native_body.pop("max_tokens")
                    result = await complete_native(
                        backend, attempt_spec.upstream_id, native_body, client_headers
                    )
            except httpx.HTTPError as exc:
                transport_error = True
                log.warning(
                    "upstream %s error for %s: %s",
                    attempt_spec.backend,
                    meta["rid"],
                    type(exc).__name__,
                )
                result = BackendResult(
                    status=502,
                    headers={"content-type": "application/json"},
                    json_body=openai_error(
                        f"upstream unavailable ({type(exc).__name__})",
                        "upstream_error",
                    ),
                    error=f"{type(exc).__name__}: {exc}"[:500],
                )
            except BaseException:
                self.persistence.abandon(rid)
                raise
            attempt["headers_at"] = time.time()
            attempt["status"] = result.status
            if self.quota is not None:
                # Providers volunteer plan headroom on every response; it is the
                # only signal that stays fresh without polling them.
                quota_provider = (
                    self.settings.backends[attempt_spec.backend].oauth_provider
                    or attempt_spec.backend
                )
                await self.quota.observe_headers(quota_provider, result.headers, rid)
                if attempt_spec.backend == "antigravity" and result.status == 429:
                    await self.quota.observe_google_refusal(attempt_spec.upstream_id, result.error, rid)
            if attempt_spec.backend == "antigravity" and result.status == 404:
                self._refresh_catalog_soon()
                if self._credit_exhausted(result):
                    await self.quota.observe_block(
                        quota_provider, result.error or "plan refused the request", rid
                    )
                elif result.status and result.status < 400 and quota_provider == "xai":
                    # A later success is the only signal that the Build balance
                    # came back. The billing endpoint lags and must not keep
                    # the refusal in force.
                    await self.quota.note_available(quota_provider)
            if result.error:
                attempt["error"] = result.error
            self._note_backend_result(attempt_spec.backend, attempt_spec.id, result)
            if is_auto(model_id):
                ok_turn = bool(result.status and 200 <= result.status < 400 and not result.error)
                self.bandit.record(attempt_spec.id, clean=ok_turn)
            if self.metrics:
                self.metrics.inc(
                    "frack_backend_attempts_total",
                    backend=attempt_spec.backend,
                    model=attempt_spec.id,
                    status=result.status,
                )
                self.metrics.observe(
                    "frack_backend_attempt_duration_seconds",
                    time.monotonic() - attempt_started,
                    backend=attempt_spec.backend,
                    status=result.status,
                )
                if result.status == 429:
                    self.metrics.inc(
                        "frack_backend_rate_limits_total", backend=attempt_spec.backend
                    )
                elif transport_error:
                    self.metrics.inc(
                        "frack_backend_errors_total",
                        backend=attempt_spec.backend,
                        kind="transport",
                    )
                elif result.status >= 500:
                    self.metrics.inc(
                        "frack_backend_errors_total",
                        backend=attempt_spec.backend,
                        kind="http_5xx",
                    )
            version_retry = False
            gate = parse_version_gate(
                result.status or 0,
                f"{result.error or ''} {json.dumps(result.json_body or {})}",
            )
            if gate and self.identity and not meta.get("version_gate_retried"):
                which, required = gate
                if self.identity.raise_to(which, required):
                    meta["version_gate_retried"] = True
                    await persist_floor(self.conn, which, required)
                    specs.insert(index, attempt_spec)
                    version_retry = True
                    log.warning("raised %s client version to %s and retrying", which, required)
            unsupported_retry = False
            overflow_retry = False
            if (
                not version_retry
                and self._context_overflow(result)
                and universal_ctx is not None
                and not meta.get("context_overflow_retried")
            ):
                bigger = self._larger_context_spec(attempt_spec, result, universal_ctx)
                if bigger is not None:
                    meta["context_overflow_retried"] = True
                    specs[:] = self._queue_retry(specs, index, bigger)
                    overflow_retry = True
            if (
                not version_retry
                and not overflow_retry
                and self._model_unsupported(result)
                and universal_ctx is not None
                and not meta.get("unsupported_retried")
            ):
                self._cooldowns[(attempt_spec.backend, attempt_spec.id)] = (
                    time.time() + 6 * 3600,
                    400,
                )
                nxt = self._supported_alternate(attempt_spec, universal_ctx, protocol)
                if nxt is not None:
                    meta["unsupported_retried"] = True
                    specs[:] = self._queue_retry(specs, index, nxt)
                    unsupported_retry = True
            if (
                not version_retry
                and not overflow_retry
                and not unsupported_retry
                and (not self._retryable(result) or index == len(specs))
            ):
                spec = attempt_spec
                break
            attempt["finished_at"] = time.time()
            attempt["failover"] = (
                "client_version_gate" if version_retry
                else "context_overflow" if overflow_retry
                else "model_unsupported" if unsupported_retry
                else "retryable_pre_response_failure"
            )
            meta.setdefault("failed_attempts", []).append({
                "model": attempt_spec.id,
                "status": result.status,
                "upstream_request": result.upstream_request,
                "native": result.native,
                "response": result.json_body,
                "usage": result.usage,
            })
            if self.metrics:
                self.metrics.inc(
                    "frack_backend_failovers_total",
                    from_backend=attempt_spec.backend,
                    to_backend=specs[index].backend,
                    reason=attempt["failover"],
                )

        meta["spec"] = spec
        meta["request"] = clean
        if auto_request and session_id and result.status < 400:
            self._session_route[session_key] = (episode_index, spec.id, time.time())
            if len(self._session_route) > 10_000:
                self._session_route.pop(next(iter(self._session_route)))
            if policy_v2 is not None:
                self._remember_session(
                    session_key, model=spec.id,
                    effort=route_effort or EFFORT_FLOOR,
                    prompt_estimate=prompt_estimate, episode_index=episode_index,
                    streak=int(policy_v2.get("streak") or 0),
                    latched=policy_v2.get("latched"), now=time.time(),
                )
        if result.stream is None:
            await self.persist(meta, result)
        return result, meta

    async def persist(self, meta: dict, result: BackendResult, *, aborted: bool = False) -> None:
        with anyio.CancelScope(shield=True):
            try:
                await self._persist(meta, result, aborted=aborted)
            except Exception:
                log.exception("failed to persist rollout %s", meta.get("rid"))

    async def _persist(self, meta: dict, result: BackendResult, *, aborted: bool) -> None:
        decider_task = meta.get("decider_task")
        if decider_task is not None:
            try:
                verdict = await decider_task
                if verdict is not None:
                    meta["decider_shadow"] = verdict.to_json()
            except Exception:
                log.debug("decider shadow task failed", exc_info=True)
        key: ApiKey = meta["key"]
        spec: ModelSpec = meta["spec"]
        usage = result.usage or {}
        prompt = _token_count(
            usage.get("prompt_tokens"),
            # ensure_ascii=False to match prompt_tokens(): the default escapes
            # every non-ASCII character to \uXXXX, inflating this fallback ~3x
            # and overcharging the key's daily cap on non-English prompts.
            0 if result.status >= 400 else prompt_tokens(meta.get("request")),
        )
        completion = _token_count(
            usage.get("completion_tokens"),
            estimate_tokens(result.output_text or ""),
        )
        cached = usage.get("cached_tokens")
        if cached is None:
            details = usage.get("prompt_tokens_details")
            cached = details.get("cached_tokens") if isinstance(details, dict) else None
        cached = _token_count(cached, 0) if cached is not None else None
        error = result.error
        if error and not aborted and result.status < 400:
            self._note_backend_result(spec.backend, spec.id, BackendResult(status=502, error=error))
        if error and aborted:
            error = f"client aborted; {error}"
        elif aborted:
            error = "client aborted"
        completed_at = time.time()
        attempts = meta.get("route_attempts") or []
        if attempts:
            attempts[-1]["finished_at"] = completed_at
            attempts[-1]["status"] = result.status
            attempts[-1]["aborted"] = aborted
            if error:
                attempts[-1]["error"] = error
        if result.status and result.status < 400 and not aborted:
            await _record_prepaid_spend(
                self.quota, self.settings, spec, usage, meta.get("rid"),
            )
            details = usage.get("prompt_tokens_details") or {}
            trip = self.cache_guard.observe(
                session=meta.get("session_id"), backend=spec.backend, model=spec.id,
                prompt_tokens=prompt, cached_tokens=cached or 0,
                cache_write_tokens=_token_count(details.get("cache_creation_tokens"), 0),
                metered=self._backend_metered(spec.backend),
                # A 200 whose stream carried an upstream error billed nothing.
                usage_reported=bool(result.usage) and not result.error,
            )
            if trip:
                log.error(
                    "CACHE REGRESSION on %s/%s: %d consecutive uncached requests, "
                    "~%d input tokens wasted. Halting session %s.",
                    spec.backend, spec.id, trip["consecutive_uncached"],
                    trip["wasted_input_tokens"], meta.get("session_id"),
                )
                if self.metrics:
                    self.metrics.inc(
                        "frack_cache_regression_total", backend=spec.backend, model=spec.id
                    )
        if self.metrics:
            outcome = (
                "client_aborted"
                if aborted
                else "stream_error"
                if result.error and result.status < 400
                else "upstream_error"
                if result.status >= 400
                else "success"
            )
            self.metrics.inc(
                "frack_llm_requests_total",
                backend=spec.backend,
                model=spec.id,
                status=result.status,
                stream=str(bool(meta["stream"])).lower(),
                outcome=outcome,
            )
            if outcome == "stream_error":
                self.metrics.inc(
                    "frack_backend_errors_total", backend=spec.backend, kind="stream"
                )
            self.metrics.inc(
                "frack_llm_tokens_total",
                prompt,
                backend=spec.backend,
                model=spec.id,
                type="prompt",
                source="reported" if usage.get("prompt_tokens") is not None else "estimated",
            )
            self.metrics.inc(
                "frack_llm_tokens_total",
                completion,
                backend=spec.backend,
                model=spec.id,
                type="completion",
                source="reported" if usage.get("completion_tokens") is not None else "estimated",
            )
            details = usage.get("prompt_tokens_details") or {}
            for field, token_type in (
                ("cached_tokens", "cache_read"),
                ("cache_creation_tokens", "cache_creation"),
                ("uncached_tokens", "uncached"),
            ):
                if field in details:
                    self.metrics.inc(
                        "frack_llm_input_tokens_total",
                        _token_count(details[field], 0),
                        backend=spec.backend,
                        model=spec.id,
                        type=token_type,
                    )
        native = result.native
        if meta.get("failed_attempts"):
            native = {**(native or {}), "failed_attempts": meta["failed_attempts"]}
        await self.persistence.submit(
            PersistenceRecord(
            rid=meta["rid"],
            timestamp=completed_at,
            key_id=key.id,
            key_label=key.label,
            model=spec.id,
            backend=spec.backend,
            upstream_id=spec.upstream_id,
            stream=meta["stream"],
            status=result.status,
            error=error,
            prompt_tokens=prompt,
            completion_tokens=completion,
            cached_tokens=cached,
            wall_time_s=completed_at - meta["started"],
            request=meta.get("request") or {},
            response=result.persisted_response(),
            output_text=result.output_text or "",
            thinking_text=result.thinking_text or "",
            inbound=meta.get("inbound"),
            upstream_request=result.upstream_request,
            native=native,
            session_id=meta.get("session_id"),
            session_affinity=meta.get("session_affinity"),
            usage=usage or None,
            client_ip=meta.get("client_ip"),
            user_agent=meta.get("user_agent"),
            full_rollout_jsonl=self.settings.full_rollout_jsonl,
            requested_model=str(meta.get("requested_model") or spec.id),
            route_reason=meta.get("route_reason"),
            route_policy_version=meta.get("route_policy_version"),
            route_candidates=tuple(meta.get("route_candidates") or ()),
            route_tier=meta.get("route_tier"),
            route_degraded=bool(meta.get("route_degraded")),
            route_attempts=tuple(attempts),
            decider_shadow=meta.get("decider_shadow"),
            episode_index=int(meta.get("episode_index") or 0),
            route_effort=meta.get("route_effort"),
            route_cache_state=(meta.get("route_policy_v2") or {}).get("cache_state"),
            route_streak_position=(meta.get("route_policy_v2") or {}).get("streak"),
            route_shadow=_shadow_for_row(meta.get("route_policy_v2")),
            )
        )
