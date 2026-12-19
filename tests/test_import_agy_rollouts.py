from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "tools" / "import_agy_rollouts.py"
spec = importlib.util.spec_from_file_location("import_agy_rollouts", SCRIPT)
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def _write_transcript(brain: Path, cid: str, steps: list[dict]) -> Path:
    path = brain / cid / ".system_generated" / "logs" / "transcript_full.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(s) for s in steps) + "\n", encoding="utf-8")
    return path


def test_incremental_import_is_idempotent_and_preserves_context(tmp_path):
    brain = tmp_path / "brain"
    out = tmp_path / "agy-rollouts.jsonl.gz"
    state = tmp_path / "agy-rollouts-state.json"

    tpath = _write_transcript(
        brain,
        "11111111-aaaa-bbbb-cccc-222222222222",
        [
            {"step_index": 0, "type": "USER_INPUT", "status": "DONE", "created_at": "2026-12-04T19:00:00Z", "content": "hi"},
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "status": "DONE",
                "created_at": "2026-12-04T19:00:02Z",
                "model": "gemini-4-neon-medium",
                "input_tokens": 500,
                "cache_read_tokens": 100,
                "output_tokens": 25,
                "content": "hello",
                "thinking": "greet back",
                "tool_calls": [{"name": "read_file", "args": {"Path": "/tmp/x"}}],
            },
            # In-progress turn must not be imported yet
            {"step_index": 2, "type": "PLANNER_RESPONSE", "status": "RUNNING", "created_at": "2026-12-04T19:00:05Z", "model": "gemini-4-neon-medium"},
        ],
    )

    stats1 = mod.import_transcripts(brain, out, state)
    assert stats1 == {"scanned": 1, "skipped_unchanged": 0, "imported_turns": 1, "updated_convs": 1}

    # Re-running with no changes skips immediately
    stats2 = mod.import_transcripts(brain, out, state)
    assert stats2 == {"scanned": 1, "skipped_unchanged": 1, "imported_turns": 0, "updated_convs": 0}

    # Append a tool result and a second completed turn
    with tpath.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"step_index": 2, "type": "GENERIC", "status": "DONE", "source": "TOOL", "content": "file contents"}) + "\n")
        f.write(json.dumps({
            "step_index": 3,
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "created_at": "2026-12-04T19:00:10Z",
            "model": "gemini-4-neon-medium",
            "input_tokens": 750,
            "cache_read_tokens": 400,
            "output_tokens": 40,
            "content": "all done",
            "thinking": "summarize",
        }) + "\n")

    stats3 = mod.import_transcripts(brain, out, state)
    assert stats3 == {"scanned": 1, "skipped_unchanged": 0, "imported_turns": 1, "updated_convs": 1}

    with gzip.open(out, "rt", encoding="utf-8") as gz:
        rows = [json.loads(line) for line in gz if line.strip()]
    assert len(rows) == 2
    assert rows[0]["rid"] == "agy-11111111-1"
    assert rows[0]["output_text"] == "hello"
    assert rows[0]["thinking_text"] == "greet back"
    assert rows[0]["cached_tokens"] == 100
    assert rows[0]["request"]["messages"] == [{"role": "user", "content": "hi"}]

    assert rows[1]["rid"] == "agy-11111111-3"
    assert rows[1]["output_text"] == "all done"
    assert rows[1]["request"]["delta_only"] is True
    assert len(rows[1]["delta_messages"]) == 1
    assert rows[1]["delta_messages"][0]["role"] == "tool"
    assert rows[1]["delta_messages"][0]["content"] == "file contents"
