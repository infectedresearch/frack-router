"""Read-only view of local vLLM prefix-cache health.

vLLM does not put cache hits in the OpenAI usage object, so the router cannot
see them on the request path. `/metrics` on the box is the signal. Enabling
prefix caching is a launch flag on that machine; this only reports it.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

log = logging.getLogger("frack_router.local_cache")

_POLL_SECONDS = 60.0
_TIMEOUT = httpx.Timeout(5.0, connect=3.0)


def metrics_url(base_url: str) -> str:
    """Preserve a gateway service prefix while replacing an API /v1 suffix."""
    parts = urlsplit(base_url)
    path = parts.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    return urlunsplit((parts.scheme, parts.netloc, path + "/metrics", "", ""))


def parse_vllm_metrics(text: str) -> dict[str, float | None]:
    queries = hits = kv = None
    enabled = None
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, _, rest = line.partition(" ")
        if not rest:
            continue
        try:
            value = float(rest.split()[0])
        except ValueError:
            continue
        if name.startswith("vllm:prefix_cache_queries_total"):
            queries = value
        elif name.startswith("vllm:prefix_cache_hits_total"):
            hits = value
        elif name.startswith("vllm:kv_cache_usage_perc"):
            kv = value
        elif name.startswith("vllm:cache_config_info"):
            enabled = 'enable_prefix_caching="True"' in name
    ratio = (hits / queries) if queries else None
    return {
        "queries": queries,
        "hits": hits,
        "hit_ratio": ratio,
        "kv_cache_usage": kv,
        "prefix_caching": enabled,
    }


async def poll_local_caches(settings, client: httpx.AsyncClient, metrics, store: dict[str, Any],
                            stop: asyncio.Event) -> None:
    targets = [
        (name, metrics_url(spec.base_url))
        for name, spec in settings.backends.items()
        if not spec.metered and spec.base_url.startswith("http://")
    ]
    while not stop.is_set():
        if not targets:
            await stop.wait()
            return
        for name, url in targets:
            try:
                response = await client.get(url, timeout=_TIMEOUT)
                response.raise_for_status()
                parsed = parse_vllm_metrics(response.text)
            except Exception as exc:
                log.debug("local cache scrape failed for %s: %s", name, type(exc).__name__)
                continue
            store[name] = parsed
            labels = {"backend": name}
            if parsed["queries"] is not None:
                metrics.set("frack_vllm_prefix_cache_queries", parsed["queries"], **labels)
            if parsed["hits"] is not None:
                metrics.set("frack_vllm_prefix_cache_hits", parsed["hits"], **labels)
            if parsed["hit_ratio"] is not None:
                metrics.set("frack_vllm_prefix_cache_hit_ratio", parsed["hit_ratio"], **labels)
            if parsed["kv_cache_usage"] is not None:
                metrics.set("frack_vllm_kv_cache_usage", parsed["kv_cache_usage"], **labels)
        try:
            await asyncio.wait_for(stop.wait(), timeout=_POLL_SECONDS)
        except TimeoutError:
            continue
