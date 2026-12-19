"""Fast (<1 ms) zero-dependency turn-0 complexity classifier for cold-start routing.

Trained offline from local rollouts (`tools/train_turn0_classifier.py`) using
hashed token/bigram + structural features and L2-regularized logistic regression.
Only consulted on cold starts (`sticky is None` and heuristic verdict is `default`),
so it never pays a warm-cache rewrite tax.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any

_WORD_RE = re.compile(r"[a-z0-9_]{2,24}")
_CODE_BLOCK_RE = re.compile(r"```|def\s+\w+|class\s+\w+|function\s+\w+|SELECT\s+.+FROM", re.I)
_FILE_PATH_RE = re.compile(r"[\w./-]+\.(?:py|ts|tsx|js|jsx|rs|go|kt|swift|sql|toml|yaml|yml|json)\b")

# Operating mode thresholds: (cheap_below, strong_above)
MODE_THRESHOLDS: dict[str, tuple[float, float]] = {
    "cost": (0.22, 0.78),
    "balanced": (0.15, 0.65),
    "intelligence": (0.08, 0.48),
}
DEFAULT_MODE = "balanced"
DEFAULT_DIM = 1024


def _hash_bucket(token: str, dim: int) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little") % dim


def extract_features(text: str, prompt_tokens: int = 0, dim: int = DEFAULT_DIM) -> dict[int, float]:
    """Extract normalized hashed unigram/bigram + structural features."""
    feats: dict[int, float] = {}
    cleaned = (text or "").strip().lower()
    words = _WORD_RE.findall(cleaned)[:400]
    for w in words:
        b = _hash_bucket("u:" + w, dim)
        feats[b] = feats.get(b, 0.0) + 1.0
    for i in range(len(words) - 1):
        b = _hash_bucket("b:" + words[i] + "_" + words[i + 1], dim)
        feats[b] = feats.get(b, 0.0) + 0.7

    # L2 normalize lexical features so long prompts don't drown structural signals
    norm = math.sqrt(sum(v * v for v in feats.values())) or 1.0
    for k in list(feats):
        feats[k] /= norm

    # Structural features in reserved high buckets
    length_score = min(1.0, math.log1p(len(cleaned)) / 9.0)
    tok_score = min(1.0, math.log1p(max(0, prompt_tokens)) / 12.0)
    has_code = 1.0 if _CODE_BLOCK_RE.search(text or "") else 0.0
    file_refs = min(1.0, len(_FILE_PATH_RE.findall(text or "")) / 5.0)
    q_marks = min(1.0, (text or "").count("?") / 3.0)

    for tag, val in (
        ("__len__", length_score),
        ("__tok__", tok_score),
        ("__code__", has_code),
        ("__files__", file_refs),
        ("__q__", q_marks),
    ):
        b = _hash_bucket(tag, dim)
        feats[b] = feats.get(b, 0.0) + val
    return feats


class Turn0Classifier:
    def __init__(self, weights: list[float], bias: float, dim: int = DEFAULT_DIM, meta: dict[str, Any] | None = None):
        self.weights = weights
        self.bias = float(bias)
        self.dim = int(dim)
        self.meta = dict(meta or {})

    @classmethod
    def load(cls, path: Path) -> Turn0Classifier | None:
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            weights = [float(x) for x in data["weights"]]
            bias = float(data.get("bias", 0.0))
            dim = int(data.get("dim", len(weights)))
            if len(weights) != dim or dim <= 0:
                return None
            return cls(weights=weights, bias=bias, dim=dim, meta=data.get("meta") or {})
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dim": self.dim,
            "bias": self.bias,
            "weights": [round(w, 6) for w in self.weights],
            "meta": self.meta,
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
        os.replace(tmp, path)

    def predict_proba(self, text: str, prompt_tokens: int = 0) -> float:
        feats = extract_features(text, prompt_tokens=prompt_tokens, dim=self.dim)
        z = self.bias
        w = self.weights
        for idx, val in feats.items():
            z += w[idx] * val
        if z >= 20.0:
            return 1.0
        if z <= -20.0:
            return 0.0
        return 1.0 / (1.0 + math.exp(-z))

    def hint(self, text: str, prompt_tokens: int = 0, mode: str | None = None) -> str | None:
        active_mode = (mode or os.environ.get("FRACK_AUTO_MODE") or DEFAULT_MODE).strip().lower()
        cheap_below, strong_above = MODE_THRESHOLDS.get(active_mode, MODE_THRESHOLDS[DEFAULT_MODE])
        prob = self.predict_proba(text, prompt_tokens=prompt_tokens)
        if prob >= strong_above:
            return "turn0_strong"
        if prob <= cheap_below and prompt_tokens < 12_000:
            return "turn0_cheap"
        return None
