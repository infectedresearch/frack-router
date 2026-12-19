"""Online contextual bandit for automatic model-drift adaptation.

Tracks per-model empirical episode outcomes (clean completion vs. failure
streak / infra error) with Beta-Bernoulli priors + gentle cost weighting.
Persisted atomically to `data/bandit-state.json`.

Guardrails:
- Requires `MIN_OBSERVATIONS` (10) episodes before influencing routing.
- Bounded bonus in `[-MAX_BONUS, +MAX_BONUS]` (`±0.15`), applied ONLY on cold
  starts (`sticky is None`) within the same quota-pressure & vetted tier.
- Never promotes an exhausted or unvetted model.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

MIN_OBSERVATIONS = 10
MAX_BONUS = 0.15
DECAY_HALF_LIFE_DAYS = 14.0


class ModelBandit:
    def __init__(self, path: Path | None = None):
        self.path = path
        # model -> {"alpha": float, "beta": float, "obs": int, "avg_cost": float, "updated_at": float}
        self._arms: dict[str, dict[str, Any]] = {}
        if path and path.is_file():
            self._load()

    def _load(self) -> None:
        if not self.path:
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("arms"), dict):
                self._arms = data["arms"]
        except (OSError, ValueError):
            self._arms = {}

    def save(self) -> None:
        if not self.path:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps({"updated_at": round(time.time(), 2), "arms": self._arms}, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(tmp, self.path)
        except OSError:
            pass

    def _decayed(self, arm: dict[str, Any], now: float) -> tuple[float, float, int]:
        alpha = float(arm.get("alpha", 1.0))
        beta = float(arm.get("beta", 1.0))
        obs = int(arm.get("obs", 0))
        updated = float(arm.get("updated_at", now))
        age_days = max(0.0, (now - updated) / 86400.0)
        if age_days > 0.1:
            factor = 0.5 ** (age_days / DECAY_HALF_LIFE_DAYS)
            alpha = 1.0 + (alpha - 1.0) * factor
            beta = 1.0 + (beta - 1.0) * factor
        return alpha, beta, obs

    def record(self, model: str, *, clean: bool, cost_usd: float = 0.0, now: float | None = None) -> None:
        if not model:
            return
        ts = time.time() if now is None else now
        arm = self._arms.get(model) or {"alpha": 2.0, "beta": 2.0, "obs": 0, "avg_cost": 0.0, "updated_at": ts}
        alpha, beta, obs = self._decayed(arm, ts)
        if clean:
            alpha += 1.0
        else:
            beta += 1.0
        obs += 1
        prev_cost = float(arm.get("avg_cost", 0.0))
        avg_cost = prev_cost * 0.9 + max(0.0, float(cost_usd)) * 0.1 if obs > 1 else max(0.0, float(cost_usd))
        self._arms[model] = {
            "alpha": round(alpha, 4),
            "beta": round(beta, 4),
            "obs": obs,
            "avg_cost": round(avg_cost, 6),
            "updated_at": round(ts, 2),
        }
        self.save()

    def bonus_for(self, models: set[str] | list[str], now: float | None = None) -> dict[str, float]:
        """Return bounded UCB-regularized quality-efficiency bonus per model."""
        ts = time.time() if now is None else now
        total_obs = sum(int(a.get("obs", 0)) for a in self._arms.values())
        out: dict[str, float] = {}
        for m in models:
            arm = self._arms.get(m)
            if not arm or int(arm.get("obs", 0)) < MIN_OBSERVATIONS:
                continue
            alpha, beta, obs = self._decayed(arm, ts)
            mean = alpha / max(alpha + beta, 1e-6)
            # Mild exploration term so newly improved models recover
            ucb = 0.05 * math.sqrt(math.log(max(total_obs, 2)) / max(obs, 1))
            # Center around 0.75 expected clean rate, clamp to [-MAX_BONUS, +MAX_BONUS]
            raw = (mean - 0.75) * 0.5 + ucb
            out[m] = round(max(-MAX_BONUS, min(MAX_BONUS, raw)), 4)
        return out

    def snapshot(self) -> dict[str, Any]:
        now = time.time()
        out: dict[str, Any] = {}
        for m, arm in sorted(self._arms.items()):
            alpha, beta, obs = self._decayed(arm, now)
            out[m] = {
                "obs": obs,
                "clean_rate": round(alpha / max(alpha + beta, 1e-6), 3),
                "avg_cost_usd": round(float(arm.get("avg_cost", 0.0)), 4),
                "active": obs >= MIN_OBSERVATIONS,
            }
        return out
