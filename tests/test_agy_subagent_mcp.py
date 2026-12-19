from __future__ import annotations

import importlib.util
import io
import json
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "tools" / "agy_subagent_mcp.py"
spec = importlib.util.spec_from_file_location("agy_subagent_mcp", SCRIPT)
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_build_delegate_cmd_defaults_and_options(tmp_path):
    cmd, cwd, timeout_s = mod.build_delegate_cmd(
        {
            "task": "Review foo.py",
            "workdir": str(tmp_path),
            "model": "gemini-4-neon-medium",
            "effort": "high",
            "mode": "plan",
            "conversation_id": "conv-123",
            "timeout_seconds": 120,
            "sandbox": True,
        },
        "/usr/local/bin/agy",
    )
    assert cwd == str(tmp_path)
    assert timeout_s == 120
    assert cmd == [
        "/usr/local/bin/agy",
        "-p",
        "Review foo.py",
        "--output-format",
        "json",
        "--print-timeout",
        "120s",
        "--mode",
        "plan",
        "--model",
        "gemini-4-neon-medium",
        "--effort",
        "high",
        "--conversation",
        "conv-123",
        "--sandbox",
    ]


def test_build_delegate_cmd_rejects_invalid_inputs(tmp_path):
    with pytest.raises(ValueError, match="task is required"):
        mod.build_delegate_cmd({"task": "   ", "workdir": str(tmp_path)}, "agy")
    with pytest.raises(ValueError, match="invalid mode"):
        mod.build_delegate_cmd({"task": "hi", "workdir": str(tmp_path), "mode": "yolo"}, "agy")
    with pytest.raises(ValueError, match="invalid effort"):
        mod.build_delegate_cmd({"task": "hi", "workdir": str(tmp_path), "effort": "ultra"}, "agy")


def test_parse_json_output_ignores_leading_warnings():
    raw = 'warning: something\n{"conversation_id":"abc","status":"SUCCESS","response":"done"}\n'
    parsed = mod._parse_json_output(raw)
    assert parsed["conversation_id"] == "abc"
    assert parsed["response"] == "done"


def test_mcp_initialize_list_and_delegate_roundtrip(tmp_path, monkeypatch):
    trace_file = tmp_path / "traces.jsonl"
    monkeypatch.setattr(mod, "TRACE_INDEX_PATH", trace_file)
    monkeypatch.setattr(mod, "BRAIN_DIR", tmp_path / "brain")
    transcript = tmp_path / "brain" / "cid-9" / ".system_generated" / "logs" / "transcript.jsonl"
    transcript.parent.mkdir(parents=True)
    transcript.write_text("{}\n")

    def fake_run(cmd, **kwargs):
        assert cmd[1:3] == ["-p", "Say hi"]
        payload = {
            "conversation_id": "cid-9",
            "status": "SUCCESS",
            "response": "hello from agy",
            "duration_seconds": 1.25,
            "num_turns": 1,
            "usage": {"input_tokens": 100, "output_tokens": 5, "cache_read_tokens": 0, "total_tokens": 105},
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

    monkeypatch.setattr(mod, "_agy_bin", lambda: "/fake/agy")
    monkeypatch.setattr(mod.subprocess, "run", fake_run)

    init = mod.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init["result"]["serverInfo"]["name"] == "agy-subagent"

    listed = mod.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    tool_names = [t["name"] for t in listed["result"]["tools"]]
    assert tool_names == ["agy_delegate", "agy_models", "agy_usage"]

    called = mod.handle_request({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {"name": "agy_delegate", "arguments": {"task": "Say hi", "workdir": str(tmp_path)}},
    })
    assert called["result"]["isError"] is False
    text = called["result"]["content"][0]["text"]
    assert "hello from agy" in text
    assert "conversation_id: cid-9" in text
    assert str(transcript) in text

    traces = [json.loads(line) for line in trace_file.read_text().splitlines()]
    assert len(traces) == 1
    assert traces[0]["conversation_id"] == "cid-9"
    assert traces[0]["transcript_path"] == str(transcript)


def test_stdio_framing_supports_ndjson_and_lsp():
    msg = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
    buf = io.BytesIO()
    mod._write_message(buf, msg, "ndjson")
    buf.seek(0)
    got, framing = mod._read_message(buf)
    assert got == msg and framing == "ndjson"

    buf2 = io.BytesIO()
    mod._write_message(buf2, msg, "lsp")
    buf2.seek(0)
    got2, framing2 = mod._read_message(buf2)
    assert got2 == msg and framing2 == "lsp"
