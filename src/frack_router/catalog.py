from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import tempfile
import time
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import httpx

from .config import ModelSpec, Settings

log = logging.getLogger("frack_router.catalog")

# Env var name OpenCode injects the stored token under when it loads our
# remote config (see `auth.env` in the well-known document).
TOKEN_ENV = "FRACKTRON_API_KEY"


class UnknownModel(KeyError):
    pass


_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_AGGREGATE_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}/[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_GPT_VER = re.compile(r"^gpt-(\d+)(?:\.(\d+))?")
_CODEX_ALLOWED = frozenset({"gpt-5.5", "gpt-5.4"})
_CODEX_DENIED = frozenset({"gpt-5.5-pro", "gpt-5.6", "gpt-5.3-codex-spark", "gpt-5.4-mini"})
_OPENAI_BLOCK_PREFIXES = (
    "o1",
    "o3",
    "o4",
    "chatgpt-",
    "text-embedding",
    "gpt-image",
    "gpt-realtime",
)
_MAX_NAME = 200
_MAX_CONTEXT = 10_000_000
_MAX_OUTPUT = 1_000_000
_MAX_RESPONSE = 8 * 1024 * 1024
_CACHE_VERSION = 2
_NAME_PREFIX = "Fracktron - "
_EFFORTS = frozenset({"none", "low", "medium", "high", "xhigh", "max"})


class CatalogError(ValueError):
    pass


@dataclass(frozen=True)
class CatalogSnapshot:
    models: tuple[ModelSpec, ...]
    by_id: Mapping[str, ModelSpec]


def _snapshot(models: tuple[ModelSpec, ...]) -> CatalogSnapshot:
    by_id: dict[str, ModelSpec] = {model.id: model for model in models}
    # Preserve the existing static-alias behavior without allowing an upstream
    # ID to override a public ID.
    for model in models:
        by_id.setdefault(model.upstream_id, model)
        if model.backend == "antigravity" and model.variants:
            for effort, _ in model.variants:
                alias = model.id + "-" + effort
                by_id.setdefault(alias, replace(model, id=alias, upstream_id=alias, variants=()))
            alias = model.id + "-tiered"
            by_id.setdefault(alias, replace(model, id=alias))
    return CatalogSnapshot(models=models, by_id=MappingProxyType(by_id))


def get_model(snapshot: CatalogSnapshot, model_id: str) -> ModelSpec:
    try:
        return snapshot.by_id[model_id]
    except KeyError:
        raise UnknownModel(model_id) from None


def _openai_subscription_ok(model_id: str) -> bool:
    if model_id in _CODEX_ALLOWED:
        return True
    if model_id in _CODEX_DENIED:
        return False
    match = _GPT_VER.match(model_id)
    if match:
        major = int(match.group(1))
        minor = int(match.group(2) or 0)
        return major > 5 or (major == 5 and minor > 4)
    return not model_id.startswith(_OPENAI_BLOCK_PREFIXES)


def _provider_allows(provider: str, model_id: str, raw: dict[str, Any]) -> bool:
    if raw.get("status") == "deprecated":
        return False
    options = raw.get("options")
    if isinstance(options, dict) and options.get("reasoningMode") == "pro":
        return False
    if provider == "openai":
        return _openai_subscription_ok(model_id)
    return True


def _input_rate(cost: Any) -> float | None:
    if not isinstance(cost, dict):
        return None
    value = cost.get("input")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return float(value)


def _positive_int(value: Any, maximum: int) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
        return None
    return value


def _reasoning_variants(provider: str, raw: dict[str, Any]) -> tuple[tuple[str, dict[str, Any]], ...]:
    if raw.get("reasoning") is not True:
        return ()
    options = raw.get("reasoning_options")
    if not isinstance(options, list):
        return ()
    for option in options:
        if not isinstance(option, dict) or option.get("type") != "effort":
            continue
        values = option.get("values")
        if not isinstance(values, list):
            continue
        efforts = [value for value in values if isinstance(value, str) and value in _EFFORTS]
        if provider == "anthropic":
            return tuple((effort, {"effort": effort}) for effort in efforts)
        return tuple((effort, {"reasoningEffort": effort}) for effort in efforts)
    return ()


def _cached_variants(value: Any) -> tuple[tuple[str, dict[str, Any]], ...]:
    if not isinstance(value, dict):
        raise CatalogError("invalid cached model variants")
    variants: list[tuple[str, dict[str, Any]]] = []
    for name, options in value.items():
        if name not in _EFFORTS or not isinstance(options, dict) or len(options) != 1:
            raise CatalogError("invalid cached model variant")
        key = "effort" if "effort" in options else "reasoningEffort"
        if options.get(key) != name:
            raise CatalogError("invalid cached model variant options")
        variants.append((name, {key: name}))
    return tuple(variants)


def _normalize_model(
    provider: str,
    model_id: Any,
    raw: Any,
    backend: str,
    *,
    require_tool_call: bool,
) -> ModelSpec | None:
    pattern = _AGGREGATE_MODEL_ID if provider == "openrouter" else _MODEL_ID
    if not isinstance(model_id, str) or not pattern.fullmatch(model_id):
        return None
    if not isinstance(raw, dict):
        return None
    if raw.get("id", model_id) != model_id:
        return None
    if not _provider_allows(provider, model_id, raw):
        return None
    name = raw.get("name")
    if (
        not isinstance(name, str)
        or not name.strip()
        or len(_NAME_PREFIX + name.strip()) > _MAX_NAME
    ):
        return None
    modalities = raw.get("modalities")
    outputs = modalities.get("output") if isinstance(modalities, dict) else None
    if not isinstance(outputs, list) or "text" not in outputs:
        return None
    if require_tool_call and raw.get("tool_call") is not True:
        return None
    limits = raw.get("limit")
    if not isinstance(limits, dict):
        return None
    context = _positive_int(limits.get("context"), _MAX_CONTEXT)
    output = _positive_int(limits.get("output"), _MAX_OUTPUT)
    if context is None or output is None:
        return None
    return ModelSpec(
        id=model_id,
        name=_NAME_PREFIX + name.strip(),
        backend=backend,
        upstream_id=model_id,
        context=context,
        output=output,
        reasoning=raw.get("reasoning") is True,
        variants=_reasoning_variants(provider, raw),
        input_rate=_input_rate(raw.get("cost")),
    )


class CatalogManager:
    def __init__(self, settings: Settings, client: httpx.AsyncClient):
        self.settings = settings
        self.client = client
        self._static = settings.models
        self._snapshot = _snapshot(self._static)
        self._lock = asyncio.Lock()
        self._task: asyncio.Task | None = None
        self._last_success: float | None = None
        self._cache_state = "not_loaded"
        self._network_state = "not_attempted"
        self._last_error: str | None = None

    @property
    def snapshot(self) -> CatalogSnapshot:
        return self._snapshot

    @property
    def cache_path(self) -> Path:
        return self.settings.data_dir / self.settings.catalog.cache_filename

    def status(self) -> dict[str, Any]:
        last_success = None
        if self._last_success is not None:
            last_success = datetime.fromtimestamp(self._last_success, timezone.utc).isoformat()
        return {
            "source_url": self.settings.catalog.source_url,
            "last_successful_refresh": last_success,
            "model_count": len(self._snapshot.models),
            "provider_backends": dict(self.settings.catalog.provider_backends),
            "cache_state": self._cache_state,
            "network_state": self._network_state,
            "last_error": self._last_error,
        }

    async def start(self) -> None:
        if not self.settings.catalog.source_url:
            self._cache_state = "disabled"
            self._network_state = "disabled"
            return
        self.load_cache()
        await self.refresh()
        self._task = asyncio.create_task(self._refresh_loop(), name="catalog-refresh")

    async def close(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass

    async def _refresh_loop(self) -> None:
        while True:
            await asyncio.sleep(self.settings.catalog.refresh_interval_seconds)
            await self.refresh()

    def _combined_snapshot(self, dynamic: Iterable[ModelSpec]) -> CatalogSnapshot:
        dynamic = tuple(dynamic)
        static_ids = {model.id for model in self._static}
        dynamic_by_id = {model.id: model for model in dynamic}
        static = []
        for model in self._static:
            if model.backend == "antigravity" and model.id.endswith("-tiered") and model.id[:-7] in dynamic_by_id:
                continue
            source = dynamic_by_id.get(model.upstream_id.rsplit("/", 1)[-1])
            if source is not None and not model.variants:
                model = replace(model, reasoning=source.reasoning, variants=source.variants)
            static.append(model)
        selected: dict[str, ModelSpec] = {}
        for model in sorted(dynamic, key=lambda item: (item.id, item.backend)):
            if model.id not in static_ids:
                selected.setdefault(model.id, model)
        return _snapshot(tuple(static) + tuple(selected.values()))

    def load_cache(self) -> bool:
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
            dynamic, refreshed_at = self._validate_cache(raw)
            static_rates = raw.get("static_input_rates", {})
            if not isinstance(static_rates, dict) or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
                for v in static_rates.values()
            ):
                raise CatalogError("invalid cached static rates")
        except FileNotFoundError:
            self._cache_state = "missing"
            return False
        except Exception as exc:
            self._cache_state = "error"
            self._last_error = self._safe_error("cache", exc)
            log.warning("catalog cache rejected: %s", type(exc).__name__)
            return False
        self._static = tuple(replace(m, input_rate=static_rates.get(m.id, m.input_rate)) for m in self._static)
        self._snapshot = self._combined_snapshot(dynamic)
        self._last_success = refreshed_at
        self._cache_state = "loaded"
        self._last_error = None
        return True

    def _validate_cache(self, raw: Any) -> tuple[list[ModelSpec], float]:
        if not isinstance(raw, dict) or raw.get("version") != _CACHE_VERSION:
            raise CatalogError("unsupported cache format")
        if raw.get("source_url") != self.settings.catalog.source_url:
            raise CatalogError("cache source does not match configured source")
        refreshed_at = raw.get("refreshed_at")
        if (
            isinstance(refreshed_at, bool)
            or not isinstance(refreshed_at, (int, float))
            or not math.isfinite(refreshed_at)
            or refreshed_at <= 0
        ):
            raise CatalogError("invalid cache refresh timestamp")
        rows = raw.get("models")
        if not isinstance(rows, list):
            raise CatalogError("invalid cached models")
        mappings = dict(self.settings.catalog.provider_backends)
        dynamic: list[ModelSpec] = []
        for row in rows:
            if not isinstance(row, dict):
                raise CatalogError("invalid cached model entry")
            provider = row.get("provider")
            backend = mappings.get(provider) if isinstance(provider, str) else None
            if backend is None:
                raise CatalogError("cached provider is not allowlisted")
            source_shape = {
                "id": row.get("id"),
                "name": row.get("name"),
                "tool_call": True,
                "modalities": {"output": ["text"]},
                "limit": {"context": row.get("context"), "output": row.get("output")},
                "reasoning": row.get("reasoning") is True,
            }
            model = _normalize_model(
                provider,
                row.get("id"),
                source_shape,
                backend,
                require_tool_call=True,
            )
            if model is None:
                continue
            if model.name != _NAME_PREFIX + str(row.get("name")):
                raise CatalogError("invalid cached model fields")
            variants = _cached_variants(row.get("variants", {}))
            if variants and not model.reasoning:
                raise CatalogError("cached reasoning metadata is inconsistent")
            rate = row.get("input_rate")
            if rate is not None and (
                isinstance(rate, bool) or not isinstance(rate, (int, float)) or rate < 0
            ):
                raise CatalogError("invalid cached input rate")
            model = replace(
                model,
                variants=variants,
                input_rate=None if rate is None else float(rate),
            )
            dynamic.append(model)
        return dynamic, float(refreshed_at)

    def _normalize_response(self, raw: Any) -> list[tuple[str, ModelSpec]]:
        if not isinstance(raw, dict):
            raise CatalogError("catalog root must be an object")
        dynamic: list[tuple[str, ModelSpec]] = []
        for provider, backend in self.settings.catalog.provider_backends:
            provider_raw = raw.get(provider)
            if not isinstance(provider_raw, dict) or not isinstance(provider_raw.get("models"), dict):
                raise CatalogError(f"catalog provider schema is invalid: {provider}")
            count_before = len(dynamic)
            for model_id, model_raw in provider_raw["models"].items():
                model = _normalize_model(
                    provider,
                    model_id,
                    model_raw,
                    backend,
                    require_tool_call=self.settings.catalog.require_tool_call,
                )
                if model is not None:
                    dynamic.append((provider, model))
            if provider_raw["models"] and len(dynamic) == count_before:
                raise CatalogError(f"catalog provider has no eligible models: {provider}")
        return dynamic

    async def _fetch(self) -> Any:
        timeout = httpx.Timeout(12.0, connect=10.0)
        async with self.client.stream(
            "GET",
            self.settings.catalog.source_url,
            headers={"Accept": "application/json", "User-Agent": "frack-router/0.1"},
            timeout=timeout,
        ) as response:
            if response.status_code != 200:
                raise CatalogError(f"catalog returned HTTP {response.status_code}")
            length = response.headers.get("content-length")
            if length and length.isdigit() and int(length) > _MAX_RESPONSE:
                raise CatalogError("catalog response exceeds size limit")
            body = bytearray()
            async for chunk in response.aiter_bytes():
                body.extend(chunk)
                if len(body) > _MAX_RESPONSE:
                    raise CatalogError("catalog response exceeds size limit")
        try:
            return json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CatalogError("catalog response is not valid JSON") from exc

    def _write_cache(self, rows: list[tuple[str, ModelSpec]], refreshed_at: float, static_rates: dict | None = None) -> None:
        payload = {
            "version": _CACHE_VERSION,
            "source_url": self.settings.catalog.source_url,
            "refreshed_at": refreshed_at,
            "static_input_rates": static_rates or {},
            "models": [
                {
                    "provider": provider,
                    "id": model.id,
                    "name": model.name.removeprefix(_NAME_PREFIX),
                    "context": model.context,
                    "output": model.output,
                    "reasoning": model.reasoning,
                    "variants": dict(model.variants),
                    "input_rate": model.input_rate,
                }
                for provider, model in sorted(rows, key=lambda item: (item[1].id, item[0]))
            ],
        }
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        temporary: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.settings.data_dir,
                prefix=f".{self.settings.catalog.cache_filename}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary = handle.name
                json.dump(payload, handle, separators=(",", ":"), sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.cache_path)
            temporary = None
        finally:
            if temporary is not None:
                try:
                    os.unlink(temporary)
                except FileNotFoundError:
                    pass

    async def refresh(self) -> bool:
        async with self._lock:
            self._network_state = "refreshing"
            try:
                raw = await self._fetch()
                for provider, backend in self.settings.catalog.provider_backends:
                    if provider == "antigravity":
                        from .google_catalog import fetch_available
                        raw[provider] = await fetch_available(self.client, self.settings.backends[backend])
                rows = self._normalize_response(raw)
                from .model_metadata import input_rate
                rows = [(provider, replace(model, input_rate=input_rate(raw, model)))
                        if model.input_rate is None else (provider, model)
                        for provider, model in rows]
                static_rates = {model.id: rate for model in self.settings.models
                                if (rate := input_rate(raw, model)) is not None}
                refreshed_at = time.time()
                self._write_cache(rows, refreshed_at, static_rates)
            except Exception as exc:
                self._network_state = "error"
                self._last_error = self._safe_error("network", exc)
                log.warning("catalog refresh failed: %s", type(exc).__name__)
                return False
            self._static = tuple(replace(m, input_rate=static_rates.get(m.id, m.input_rate)) for m in self.settings.models)
            self._snapshot = self._combined_snapshot(model for _, model in rows)
            self._last_success = refreshed_at
            self._cache_state = "written"
            self._network_state = "success"
            self._last_error = None
            return True

    @staticmethod
    def _safe_error(stage: str, exc: Exception) -> str:
        if isinstance(exc, CatalogError):
            detail = str(exc)
        elif isinstance(exc, httpx.TimeoutException):
            detail = "request timed out"
        else:
            detail = type(exc).__name__
        return f"{stage}: {detail}"[:200]


def _visible(
    snapshot: CatalogSnapshot,
    allowed: Iterable[str] | None,
    *,
    include_admin: bool = False,
    owner: int | None = None,
) -> list[ModelSpec]:
    models = [m for m in snapshot.models if m.manual_owner is None or m.manual_owner == owner]
    if not include_admin:
        models = [m for m in models if not m.admin_only]
    if allowed is None:
        return models
    wanted = set(allowed)
    return [m for m in models if m.id in wanted]


def list_openai_models(
    snapshot: CatalogSnapshot,
    allowed: Iterable[str] | None = None,
    *,
    include_admin: bool = False,
    owner: int | None = None,
) -> dict:
    return {
        "object": "list",
        "data": [
            {
                "id": spec.id,
                "object": "model",
                "created": 0,
                "owned_by": "fracktron",
                "name": spec.name,
                "context_length": spec.context,
            }
            for spec in _visible(snapshot, allowed, include_admin=include_admin, owner=owner)
        ],
    }


def provider_entry(
    settings: Settings,
    snapshot: CatalogSnapshot,
    allowed: Iterable[str] | None = None,
    *,
    with_env_key: bool,
    owner: int | None = None,
) -> dict:
    options: dict = {"baseURL": settings.public_base_url}
    if with_env_key:
        options["apiKey"] = "{env:" + TOKEN_ENV + "}"
    return {
        "npm": "@ai-sdk/openai-compatible",
        "name": "Fracktron",
        "options": options,
        "models": {
            spec.id: _opencode_model(spec, settings)
            for spec in _visible(snapshot, allowed, owner=owner)
        },
    }


def _opencode_model(spec: ModelSpec, settings: Settings) -> dict[str, Any]:
    model: dict[str, Any] = {
        "name": spec.name,
        "limit": {"context": spec.context, "output": spec.output},
    }
    if spec.reasoning:
        model["reasoning"] = True
    if spec.variants:
        model["variants"] = dict(spec.variants)
    backend = settings.backends.get(spec.backend)
    # `auto` spans providers, so no single native SDK is correct for it. The
    # protocol-pinned auto-* profiles keep one family and do get native SDKs.
    if spec.id != "auto" and backend and backend.type in ("responses", "anthropic"):
        # Per-model SDK overrides keep existing provider/model IDs and auth intact.
        model["provider"] = {
            "npm": "@ai-sdk/anthropic" if backend.type == "anthropic" else "@ai-sdk/openai",
        }
        if backend.type == "responses":
            model["options"] = {"store": False}
            if backend.flavor == "codex":
                model["options"]["include"] = ["reasoning.encrypted_content"]
    return model


def opencode_provider_block(
    settings: Settings, snapshot: CatalogSnapshot, allowed: Iterable[str] | None = None, *, owner: int | None = None
) -> dict:
    """Manual-config block: user pastes into opencode.json and then /connect."""
    return {
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "fracktron": provider_entry(settings, snapshot, allowed, with_env_key=False, owner=owner)
        },
    }


def auth_command(settings: Settings) -> list[str]:
    """Local command OpenCode runs during `opencode auth login <origin>`.

    It must print the credential to stdout. OpenCode 1.x has a terminal, so
    paste still works. OpenCode 2.x runs this from a background server with
    no terminal, so that path prints an approval URL and polls until the
    signed-in account approves.
    """
    origin = settings.public_origin.rstrip("/")
    account = settings.account_origin.rstrip("/")
    prompt = f"{account}/account/opencode"
    script = f"""
if [ -t 0 ]; then
  printf '\\nFracktron API key (from {prompt}): ' >&2
  read -r k
elif ( : </dev/tty ) >/dev/null 2>&1; then
  printf '\\nFracktron API key (from {prompt}): ' >&2
  read -r k </dev/tty
else
  printf '\\nNo terminal. Approve this login in your browser.\\n' >&2
  command -v curl >/dev/null 2>&1 || {{ printf 'curl is required for browser login\\n' >&2; exit 1; }}
  resp=$(curl -fsS --max-time 20 -H 'Accept: text/plain' -X POST '{origin}/auth/device') || {{ printf 'could not start login\\n' >&2; exit 1; }}
  url=$(printf '%s\\n' "$resp" | awk '$1=="url"{{print $2}}')
  dc=$(printf '%s\\n' "$resp" | awk '$1=="device_code"{{print $2}}')
  iv=$(printf '%s\\n' "$resp" | awk '$1=="interval"{{print $2}}')
  ex=$(printf '%s\\n' "$resp" | awk '$1=="expires_in"{{print $2}}')
  printf '%s\\nWaiting for approval...\\n' "$url" >&2
  end=$(( $(date +%s) + ${{ex:-600}} ))
  k=
  while [ "$(date +%s)" -lt "$end" ]; do
    sleep "${{iv:-3}}"
    line=$(curl -fsS --max-time 20 -H 'Accept: text/plain' '{origin}/auth/device/poll?device_code='"$dc") || {{ printf 'login poll failed\\n' >&2; exit 1; }}
    case "$line" in
      pending|slow) continue ;;
      frk_*) k=$line; break ;;
      *) printf '%s\\n' "$line" >&2; exit 1 ;;
    esac
  done
  [ -n "$k" ] || {{ printf 'login timed out\\n' >&2; exit 1; }}
fi
case "$k" in
  frk_*) printf '%s' "$k" ;;
  *) printf 'expected a key starting with frk_ (login target: {origin})\\n' >&2; exit 1 ;;
esac
""".strip()
    return ["sh", "-c", script]


def well_known_opencode(settings: Settings, snapshot: CatalogSnapshot) -> dict:
    return {
        "auth": {"command": auth_command(settings), "env": TOKEN_ENV},
        "config": {
            "$schema": "https://opencode.ai/config.json",
            "provider": {
                "fracktron": provider_entry(settings, snapshot, None, with_env_key=True)
            },
        },
    }
