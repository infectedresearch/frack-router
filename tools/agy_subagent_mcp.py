#!/usr/bin/env python3
"""Compliant Antigravity (`agy -p`) subagent MCP bridge for OpenCode.

Delegates tasks to the unmodified `agy` CLI in headless print mode (`agy -p`)
instead of proxying raw model endpoints or touching OAuth credentials.
Records a lightweight trace index linking each run to Antigravity's native
local transcript (`transcript.jsonl`).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "agy-subagent", "version": "0.1.0"}

DEFAULT_TIMEOUT_S = 300
MAX_TIMEOUT_S = 1800
VALID_MODES = frozenset({"plan", "accept-edits", "auto"})
VALID_EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max"})

BRAIN_DIR = Path.home() / ".gemini" / "antigravity-cli" / "brain"
TRACE_INDEX_PATH = Path.home() / ".local" / "share" / "opencode" / "agy-subagent-traces.jsonl"

TOOLS = [
    {
        "name": "agy_delegate",
        "description": (
            "Delegate a self-contained coding, research, or review task to the unmodified "
            "Antigravity (`agy -p`) agent harness. Returns the agent's final response, "
            "conversation_id (for follow-up turns), token usage, and local transcript path."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Clear, self-contained task description for the Antigravity subagent.",
                },
                "workdir": {
                    "type": "string",
                    "description": "Absolute working directory for the task (defaults to current directory).",
                },
                "model": {
                    "type": "string",
                    "description": "Optional model ID from agy_models (e.g. gemini-4-neon-medium).",
                },
                "effort": {
                    "type": "string",
                    "enum": ["low", "medium", "high", "xhigh", "max"],
                    "description": "Optional reasoning effort level.",
                },
                "mode": {
                    "type": "string",
                    "enum": ["plan", "accept-edits", "auto"],
                    "description": "Execution mode: plan (read-only), accept-edits, or auto (default).",
                },
                "conversation_id": {
                    "type": "string",
                    "description": "Optional conversation_id from a previous agy_delegate call to continue.",
                },
                "timeout_seconds": {
                    "type": "integer",
                    "minimum": 10,
                    "maximum": MAX_TIMEOUT_S,
                    "description": f"Timeout in seconds (default {DEFAULT_TIMEOUT_S}, max {MAX_TIMEOUT_S}).",
                },
                "sandbox": {
                    "type": "boolean",
                    "description": "Run with --sandbox terminal restrictions enabled.",
                },
            },
            "required": ["task"],
            "additionalProperties": False,
        },
    },
    {
        "name": "agy_models",
        "description": "List models currently available in the local Antigravity CLI (`agy models`).",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "agy_usage",
        "description": "Check current Antigravity account quota usage (`agy usage`).",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
]


def _agy_bin() -> str:
    env_bin = os.environ.get("AGY_BIN")
    if env_bin:
        return env_bin
    found = shutil.which("agy")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / "agy"
    if candidate.is_file():
        return str(candidate)
    raise FileNotFoundError("agy binary not found on PATH or at ~/.local/bin/agy")


def _parse_json_output(stdout: str) -> dict[str, Any]:
    """Extract the final JSON object from `agy -p --output-format json` stdout."""
    text = stdout.strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                parsed = json.loads(line)
                if isinstance(parsed, dict):
                    return parsed
            except ValueError:
                continue
    return {"response": text}


def _transcript_path(conversation_id: str | None) -> str | None:
    if not conversation_id:
        return None
    candidate = BRAIN_DIR / conversation_id / ".system_generated" / "logs" / "transcript.jsonl"
    return str(candidate) if candidate.is_file() else None


def _record_trace(entry: dict[str, Any], index_path: Path | None = None) -> None:
    target = index_path or TRACE_INDEX_PATH
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, separators=(",", ":")) + "\n")
    except OSError:
        pass


def build_delegate_cmd(args: dict[str, Any], agy_bin: str) -> tuple[list[str], str, int]:
    task = str(args.get("task") or "").strip()
    if not task:
        raise ValueError("task is required and must be non-empty")

    workdir = str(args.get("workdir") or os.getcwd())
    if not Path(workdir).is_dir():
        raise ValueError(f"workdir does not exist or is not a directory: {workdir}")

    timeout_s = int(args.get("timeout_seconds") or DEFAULT_TIMEOUT_S)
    timeout_s = max(10, min(MAX_TIMEOUT_S, timeout_s))

    cmd = [
        agy_bin,
        "-p",
        task,
        "--output-format",
        "json",
        "--print-timeout",
        f"{timeout_s}s",
    ]
    mode = args.get("mode")
    if mode is not None:
        if mode not in VALID_MODES:
            raise ValueError(f"invalid mode: {mode}")
        cmd.extend(["--mode", mode])
    else:
        cmd.extend(["--mode", "auto"])

    model = args.get("model")
    if model:
        cmd.extend(["--model", str(model)])

    effort = args.get("effort")
    if effort:
        if effort not in VALID_EFFORTS:
            raise ValueError(f"invalid effort: {effort}")
        cmd.extend(["--effort", str(effort)])

    conv_id = args.get("conversation_id")
    if conv_id:
        cmd.extend(["--conversation", str(conv_id)])

    if args.get("sandbox"):
        cmd.append("--sandbox")

    return cmd, workdir, timeout_s


def run_delegate(args: dict[str, Any]) -> dict[str, Any]:
    cmd, workdir, timeout_s = build_delegate_cmd(args, _agy_bin())
    started = time.time()
    try:
        proc = subprocess.run(
            cmd,
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=timeout_s + 15,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "isError": True,
            "content": [{"type": "text", "text": f"agy_delegate timed out after {timeout_s}s."}],
        }

    data = _parse_json_output(proc.stdout)
    conv_id = data.get("conversation_id")
    transcript = _transcript_path(conv_id)
    status = data.get("status") or ("SUCCESS" if proc.returncode == 0 else f"EXIT_{proc.returncode}")
    response_text = str(data.get("response") or "").strip()

    _record_trace({
        "ts": round(started, 3),
        "conversation_id": conv_id,
        "workdir": workdir,
        "model": args.get("model"),
        "mode": args.get("mode") or "auto",
        "effort": args.get("effort"),
        "status": status,
        "returncode": proc.returncode,
        "duration_seconds": data.get("duration_seconds") or round(time.time() - started, 3),
        "num_turns": data.get("num_turns"),
        "usage": data.get("usage"),
        "transcript_path": transcript,
    })

    if proc.returncode != 0 and not response_text:
        err = (proc.stderr or proc.stdout or f"agy exited with code {proc.returncode}").strip()
        return {"isError": True, "content": [{"type": "text", "text": err[:4000]}]}

    meta_lines = [
        f"status: {status}",
        f"conversation_id: {conv_id or 'unknown'}",
    ]
    if data.get("duration_seconds") is not None:
        meta_lines.append(f"duration_s: {float(data['duration_seconds']):.2f}")
    if isinstance(data.get("usage"), dict):
        u = data["usage"]
        meta_lines.append(
            f"tokens: in={u.get('input_tokens', 0)} out={u.get('output_tokens', 0)} "
            f"cache_read={u.get('cache_read_tokens', 0)} total={u.get('total_tokens', 0)}"
        )
    if transcript:
        meta_lines.append(f"transcript: {transcript}")

    body = response_text + "\n\n---\n" + " | ".join(meta_lines)
    return {
        "isError": proc.returncode != 0,
        "content": [{"type": "text", "text": body}],
    }


def run_simple_subcommand(subcmd: str) -> dict[str, Any]:
    proc = subprocess.run(
        [_agy_bin(), subcmd],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    out = (proc.stdout or proc.stderr or "").strip()
    return {
        "isError": proc.returncode != 0,
        "content": [{"type": "text", "text": out or f"agy {subcmd} exited {proc.returncode}"}],
    }


def handle_request(msg: dict[str, Any]) -> dict[str, Any] | None:
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "notifications/initialized" or req_id is None:
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        try:
            if name == "agy_delegate":
                result = run_delegate(arguments)
            elif name == "agy_models":
                result = run_simple_subcommand("models")
            elif name == "agy_usage":
                result = run_simple_subcommand("usage")
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unknown tool: {name}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"isError": True, "content": [{"type": "text", "text": str(exc)}]},
            }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def _read_message(stream) -> tuple[dict[str, Any] | None, str]:
    """Read one JSON-RPC message, supporting both NDJSON and Content-Length framing."""
    while True:
        line = stream.readline()
        if not line:
            return None, "ndjson"
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = stream.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = stream.read(length)
            return json.loads(body.decode("utf-8")), "lsp"
        return json.loads(stripped.decode("utf-8")), "ndjson"


def _write_message(stream, msg: dict[str, Any], framing: str) -> None:
    raw = json.dumps(msg, separators=(",", ":")).encode("utf-8")
    if framing == "lsp":
        stream.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw)
    else:
        stream.write(raw + b"\n")
    stream.flush()


def main() -> int:
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    while True:
        try:
            msg, framing = _read_message(stdin)
        except Exception as exc:
            sys.stderr.write(f"agy-subagent read error: {exc}\n")
            return 1
        if msg is None:
            return 0
        resp = handle_request(msg)
        if resp is not None:
            _write_message(stdout, resp, framing)


if __name__ == "__main__":
    raise SystemExit(main())
