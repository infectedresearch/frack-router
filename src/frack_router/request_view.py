"""Read-only chat view for episode labels; never used for upstream dispatch."""
from typing import Any


def request_messages(request: dict[str, Any]) -> list[dict[str, Any]]:
    source = request.get("messages", request.get("input", []))
    if isinstance(source, str):
        return [{"role": "user", "content": source}]
    if not isinstance(source, list):
        return []
    messages = []
    for item in source:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "function_call_output":
            messages.append({"role": "tool", "content": item.get("output", "")})
        elif item.get("type") == "function_call":
            messages.append({"role": "assistant", "tool_calls": [{"function": {"name": item.get("name"), "arguments": item.get("arguments")}}]})
        elif item.get("role"):
            content = item.get("content")
            if not isinstance(content, list):
                messages.append(item)
                continue
            blocks = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_result":
                    messages.append({"role": "tool", "content": block.get("content", "")})
                elif block.get("type") in ("input_text", "output_text", "text"):
                    blocks.append({"type": "text", "text": block.get("text", "")})
            if blocks or item.get("role") == "assistant" or not any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in content
            ):
                messages.append({**item, "content": blocks})
    return messages
