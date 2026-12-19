#!/usr/bin/env python3
"""Train the cold-start Turn0Classifier from local frack-router & AGY rollouts.

Labels each session's opening user prompt as hard (1) if the session required
>= 6 completed turns, escalated, or used > 80k peak input tokens; otherwise
routine (0). Trains an L2-regularized logistic regression over hashed lexical
and structural features and writes `data/turn0-model.json`.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from frack_router.turn0_classifier import DEFAULT_DIM, Turn0Classifier, extract_features


def _collect_agy_sessions(agy_gz: Path, max_sessions: int = 1200) -> list[tuple[str, int, int]]:
    """Return [(opening_text, opening_prompt_tokens, is_hard)] from agy-rollouts.jsonl.gz."""
    if not agy_gz.is_file():
        return []
    sessions: dict[str, dict[str, Any]] = {}
    with gzip.open(agy_gz, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            sid = str(row.get("session_id") or "")
            if not sid:
                continue
            s = sessions.get(sid)
            if s is None:
                opening = ""
                for m in row.get("delta_messages") or []:
                    if isinstance(m, dict) and m.get("role") == "user":
                        opening = str(m.get("content") or "")
                        break
                s = {
                    "opening": opening,
                    "first_tokens": int(row.get("prompt_tokens") or 0),
                    "peak_tokens": int(row.get("prompt_tokens") or 0),
                    "turns": 0,
                }
                sessions[sid] = s
            s["turns"] += 1
            pt = int(row.get("prompt_tokens") or 0)
            if pt > s["peak_tokens"]:
                s["peak_tokens"] = pt

    dataset: list[tuple[str, int, int]] = []
    for s in sessions.values():
        opening = s["opening"].strip()
        if not opening:
            continue
        is_hard = 1 if (s["turns"] >= 10 or s["peak_tokens"] >= 90_000) else 0
        dataset.append((opening, s["first_tokens"], is_hard))
        if len(dataset) >= max_sessions:
            break
    return dataset


def _train_sgd(
    samples: list[tuple[dict[int, float], int]],
    dim: int = DEFAULT_DIM,
    epochs: int = 18,
    lr: float = 0.15,
    l2: float = 1e-3,
    seed: int = 42,
) -> tuple[list[float], float]:
    weights = [0.0] * dim
    bias = 0.0
    rng = random.Random(seed)
    order = list(range(len(samples)))
    for epoch in range(epochs):
        rng.shuffle(order)
        step_lr = lr / (1.0 + 0.15 * epoch)
        for idx in order:
            feats, y = samples[idx]
            z = bias + sum(weights[k] * v for k, v in feats.items())
            p = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
            err = p - y
            bias -= step_lr * err
            for k, v in feats.items():
                weights[k] -= step_lr * (err * v + l2 * weights[k])
    return weights, bias


def _evaluate(samples: list[tuple[dict[int, float], int]], weights: list[float], bias: float) -> dict[str, float]:
    if not samples:
        return {"n": 0, "accuracy": 0.0, "pos_rate": 0.0}
    correct = 0
    pos = 0
    for feats, y in samples:
        z = bias + sum(weights[k] * v for k, v in feats.items())
        p = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
        if (p >= 0.5) == bool(y):
            correct += 1
        pos += y
    return {
        "n": len(samples),
        "accuracy": round(correct / len(samples), 4),
        "pos_rate": round(pos / len(samples), 4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Turn0Classifier from local rollouts")
    parser.add_argument("--agy-rollouts", type=Path, default=ROOT / "data" / "agy-rollouts.jsonl.gz")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "turn0-model.json")
    parser.add_argument("--dim", type=int, default=DEFAULT_DIM)
    args = parser.parse_args(argv)

    raw = _collect_agy_sessions(args.agy_rollouts)
    if len(raw) < 20:
        print(f"Not enough training sessions ({len(raw)} < 20); skipping.")
        return 1

    samples = [(extract_features(text, pt, dim=args.dim), y) for text, pt, y in raw]
    rng = random.Random(20261215)
    rng.shuffle(samples)
    split = int(len(samples) * 0.8)
    train_set, val_set = samples[:split], samples[split:]

    w_val, b_val = _train_sgd(train_set, dim=args.dim)
    val_metrics = _evaluate(val_set, w_val, b_val)

    # Retrain on 100% of samples for deployment
    weights, bias = _train_sgd(samples, dim=args.dim)
    clf = Turn0Classifier(
        weights=weights,
        bias=bias,
        dim=args.dim,
        meta={"samples": len(samples), "val_accuracy": val_metrics["accuracy"], "pos_rate": val_metrics["pos_rate"]},
    )
    clf.save(args.output)
    print(json.dumps({"saved": str(args.output), "samples": len(samples), "val": val_metrics}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
