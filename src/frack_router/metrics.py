from __future__ import annotations

import math
import threading
from collections import defaultdict
from collections.abc import Iterable
from time import monotonic, time

_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600)


def _labels(values: dict[str, object] | None) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((key, str(value)) for key, value in (values or {}).items()))


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _suffix(labels: Iterable[tuple[str, str]]) -> str:
    values = list(labels)
    if not values:
        return ""
    return "{" + ",".join(f'{key}="{_escape(value)}"' for key, value in values) + "}"


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = defaultdict(float)
        self._gauges: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._histograms: dict[
            tuple[str, tuple[tuple[str, str], ...]], tuple[list[int], float, int]
        ] = {}
        self.set("frack_process_start_time_seconds", time())

    def inc(self, name: str, value: float = 1, **labels: object) -> None:
        with self._lock:
            self._counters[(name, _labels(labels))] += value

    def set(self, name: str, value: float, **labels: object) -> None:
        with self._lock:
            self._gauges[(name, _labels(labels))] = value

    def add(self, name: str, value: float, **labels: object) -> None:
        key = (name, _labels(labels))
        with self._lock:
            self._gauges[key] = self._gauges.get(key, 0) + value

    def observe(self, name: str, value: float, **labels: object) -> None:
        key = (name, _labels(labels))
        with self._lock:
            counts, total, count = self._histograms.get(
                key, ([0 for _ in _BUCKETS], 0.0, 0)
            )
            for index, bound in enumerate(_BUCKETS):
                if value <= bound:
                    counts[index] += 1
            self._histograms[key] = (counts, total + value, count + 1)

    def render(self) -> str:
        lines: list[str] = []
        with self._lock:
            for (name, labels), value in sorted(self._counters.items()):
                lines.append(f"{name}{_suffix(labels)} {value:g}")
            for (name, labels), value in sorted(self._gauges.items()):
                lines.append(f"{name}{_suffix(labels)} {value:g}")
            for (name, labels), (counts, total, count) in sorted(self._histograms.items()):
                for bound, bucket_count in zip(_BUCKETS, counts, strict=True):
                    bucket_labels = tuple(sorted((*labels, ("le", f"{bound:g}"))))
                    lines.append(f"{name}_bucket{_suffix(bucket_labels)} {bucket_count}")
                inf_labels = tuple(sorted((*labels, ("le", "+Inf"))))
                lines.append(f"{name}_bucket{_suffix(inf_labels)} {count}")
                lines.append(f"{name}_sum{_suffix(labels)} {total:g}")
                lines.append(f"{name}_count{_suffix(labels)} {count}")
        return "\n".join(lines) + "\n"


class MetricsMiddleware:
    def __init__(self, app, metrics: Metrics):
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") == "/metrics":
            await self.app(scope, receive, send)
            return
        started = monotonic()
        status = 500
        finished = False
        self.metrics.add("frack_http_requests_in_flight", 1, method=scope["method"])

        async def observed_send(message):
            nonlocal status, finished
            if message["type"] == "http.response.start":
                status = int(message["status"])
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                finished = True
            await send(message)

        try:
            await self.app(scope, receive, observed_send)
        finally:
            route = getattr(scope.get("route"), "path", None) or "unmatched"
            self.metrics.inc(
                "frack_http_requests_total",
                method=scope["method"],
                route=route,
                status=status,
            )
            self.metrics.observe(
                "frack_http_request_duration_seconds",
                monotonic() - started,
                method=scope["method"],
                route=route,
                status=status,
            )
            self.metrics.add("frack_http_requests_in_flight", -1, method=scope["method"])
            if not finished:
                self.metrics.inc("frack_http_disconnects_total", route=route)


def finite(value: float) -> float:
    return value if math.isfinite(value) else 0.0
