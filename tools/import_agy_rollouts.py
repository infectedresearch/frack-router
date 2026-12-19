#!/usr/bin/env python3
"""Incrementally import local Antigravity CLI transcripts into frack-router rollout format.

Reads `~/.gemini/antigravity-cli/brain/<id>/.system_generated/logs/transcript_full.jsonl`
(falling back to `transcript.jsonl`) and appends new completed `PLANNER_RESPONSE` turns
as `frack-router`-compatible JSONL records to `data/agy-rollouts.jsonl.gz`.

Safe for recurring execution (systemd timer / cron): uses an exclusive flock and
tracks `{conversation_id: {step_index, mtime_ns, size}}` in `data/agy-rollouts-state.json`
so every turn is imported at most once and unchanged files are skipped immediately.
"""
from __future__ import annotations

import argparse
import datetime
import fcntl
import gzip
import json
import os
import sys
from pathlib import Path
from typing import Any

DEFAULT_BRAIN_DIR = Path.home() / ".gemini" / "antigravity-cli" / "brain"
DEFAULT_DATA_DIR = Path("/path/to/frack-router/data")


def _parse_iso_ts(value: str | None) -> float:
    if not value:
        return 0.0
    try:
        dt = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
        return dt.timestamp()
    except ValueError:
        return 0.0


def _step_to_message(step: dict[str, Any]) -> dict[str, Any] | None:
    stype = step.get("type")
    if stype == "USER_INPUT":
        return {"role": "user", "content": step.get("content") or ""}
    if stype == "SYSTEM_MESSAGE":
        return {"role": "system", "content": step.get("content") or ""}
    if stype == "PLANNER_RESPONSE":
        if step.get("status") != "DONE":
            return None
        msg: dict[str, Any] = {"role": "assistant", "content": step.get("content") or ""}
        if step.get("thinking"):
            msg["reasoning_content"] = step["thinking"]
        if step.get("tool_calls"):
            msg["tool_calls"] = step["tool_calls"]
        return msg
    if stype == "GENERIC":
        content = step.get("content")
        if content is None and step.get("error"):
            content = json.dumps({"error": step["error"]})
        if content is None:
            return None
        return {
            "role": "tool",
            "source": step.get("source"),
            "status": step.get("status"),
            "content": content,
        }
    if stype == "CHECKPOINT":
        return {"role": "system", "checkpoint": True, "content": step.get("content") or ""}
    return None


def build_rollout_record(
    conversation_id: str,
    step: dict[str, Any],
    delta_messages: list[dict[str, Any]],
) -> dict[str, Any]:
    step_index = int(step.get("step_index") or 0)
    model = str(step.get("model") or "antigravity-unknown")
    prompt_tokens = int(step.get("input_tokens") or 0)
    completion_tokens = int(step.get("output_tokens") or 0)
    cached_tokens = int(step.get("cache_read_tokens") or 0)
    content = str(step.get("content") or "")
    thinking = str(step.get("thinking") or "")
    ts = _parse_iso_ts(step.get("created_at"))
    session_id = f"agy_{conversation_id}"

    assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
    if step.get("tool_calls"):
        assistant_msg["tool_calls"] = step["tool_calls"]

    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    request_obj = {"model": model, "messages": list(delta_messages), "delta_only": True}
    response_obj = {
        "id": f"agy-{conversation_id[:8]}-{step_index}",
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": assistant_msg, "finish_reason": "stop"}],
        "usage": usage,
    }
    return {
        "rid": f"agy-{conversation_id[:8]}-{step_index}",
        "step_index": step_index,
        "timestamp": ts,
        "key_id": None,
        "key_label": "agy-local",
        "model": model,
        "backend": "antigravity-cli",
        "upstream_id": model,
        "stream": True,
        "status": 200,
        "error": None,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "wall_time_s": None,
        "client_ip": "127.0.0.1",
        "user_agent": "antigravity-cli/local-import",
        "request": request_obj,
        "delta_messages": list(delta_messages),
        "response": response_obj,
        "output_text": content,
        "thinking_text": thinking,
        "usage": usage,
        "session_id": session_id,
        "session_affinity": session_id,
        "native": step,
        "requested_model": model,
        "route_reason": "agy_transcript_import",
        "route_policy_version": None,
        "route_candidates": [model],
        "route_attempts": [{"attempt": 1, "model": model, "backend": "antigravity-cli", "status": 200}],
    }


def _find_transcript(conv_dir: Path) -> Path | None:
    logs_dir = conv_dir / ".system_generated" / "logs"
    full = logs_dir / "transcript_full.jsonl"
    if full.is_file():
        return full
    compact = logs_dir / "transcript.jsonl"
    if compact.is_file():
        return compact
    return None


def _load_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"conversations": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("conversations"), dict):
            return data
    except (OSError, ValueError):
        pass
    return {"conversations": {}}


def _save_state(path: Path, state: dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def import_transcripts(
    brain_dir: Path = DEFAULT_BRAIN_DIR,
    output_path: Path = DEFAULT_DATA_DIR / "agy-rollouts.jsonl.gz",
    state_path: Path = DEFAULT_DATA_DIR / "agy-rollouts-state.json",
) -> dict[str, int]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = state_path.with_suffix(".lock")
    with lock_path.open("w", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        state = _load_state(state_path)
        convs: dict[str, dict[str, int]] = state["conversations"]

        scanned = 0
        skipped_unchanged = 0
        imported_turns = 0
        updated_convs = 0

        if not brain_dir.is_dir():
            return {"scanned": 0, "skipped_unchanged": 0, "imported_turns": 0, "updated_convs": 0}

        gz = None
        try:
            for conv_dir in sorted(brain_dir.iterdir()):
                if not conv_dir.is_dir():
                    continue
                transcript = _find_transcript(conv_dir)
                if transcript is None:
                    continue
                scanned += 1
                cid = conv_dir.name
                st = transcript.stat()
                prev = convs.get(cid) or {}
                if prev.get("mtime_ns") == st.st_mtime_ns and prev.get("size") == st.st_size:
                    skipped_unchanged += 1
                    continue

                last_step = int(prev.get("last_step", -1))
                max_imported_step = last_step
                delta_messages: list[dict[str, Any]] = []
                new_for_conv = 0

                try:
                    with transcript.open("r", encoding="utf-8", errors="replace") as f:
                        for raw_line in f:
                            raw_line = raw_line.strip()
                            if not raw_line:
                                continue
                            try:
                                step = json.loads(raw_line)
                            except ValueError:
                                continue
                            if not isinstance(step, dict):
                                continue
                            step_idx = int(step.get("step_index") or 0)
                            if step.get("type") == "PLANNER_RESPONSE":
                                if step.get("status") != "DONE":
                                    continue
                                if step_idx > last_step:
                                    if gz is None:
                                        gz = gzip.open(output_path, "ab", compresslevel=5)
                                    record = build_rollout_record(cid, step, delta_messages)
                                    gz.write((json.dumps(record, separators=(",", ":")) + "\n").encode("utf-8"))
                                    new_for_conv += 1
                                    if step_idx > max_imported_step:
                                        max_imported_step = step_idx
                                delta_messages.clear()
                                continue
                            msg = _step_to_message(step)
                            if msg is not None:
                                delta_messages.append(msg)
                except OSError:
                    continue

                convs[cid] = {
                    "last_step": max_imported_step,
                    "mtime_ns": st.st_mtime_ns,
                    "size": st.st_size,
                }
                if new_for_conv:
                    imported_turns += new_for_conv
                    updated_convs += 1
        finally:
            if gz is not None:
                gz.close()

        _save_state(state_path, state)

        return {
            "scanned": scanned,
            "skipped_unchanged": skipped_unchanged,
            "imported_turns": imported_turns,
            "updated_convs": updated_convs,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import Antigravity transcripts into frack-router rollout JSONL.gz")
    parser.add_argument("--brain-dir", type=Path, default=DEFAULT_BRAIN_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_DATA_DIR / "agy-rollouts.jsonl.gz")
    parser.add_argument("--state", type=Path, default=DEFAULT_DATA_DIR / "agy-rollouts-state.json")
    args = parser.parse_args(argv)
    stats = import_transcripts(args.brain_dir, args.output, args.state)
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
