from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import anyio
import httpx

from ..config import BackendSpec
from .base import BackendResult, NativeCapture, response_headers


def _extract_text_from_json(body: dict[str, Any]) -> str:
    choices = body.get("choices") or []
    parts: list[str] = []
    for choice in choices:
        msg = choice.get("message") or {}
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text") or ""))
                elif isinstance(block, str):
                    parts.append(block)
    return "".join(parts)


def _error_message(data: Any) -> str:
    if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
        data = data[0]  # Google OpenAI-compatible API wraps billing errors in an array.
    err = data.get("error") if isinstance(data, dict) else None
    if isinstance(err, dict):
        msg = err.get("message") or err.get("code") or err.get("type")
        if msg:
            return str(msg)[:1000]
    if isinstance(err, str):
        return err[:1000]
    if isinstance(data, dict):
        for key in ("message", "detail", "error_description"):
            if data.get(key):
                return str(data[key])[:1000]
        try:
            dumped = json.dumps(data, ensure_ascii=False)
        except TypeError:
            dumped = str(data)
        if dumped and dumped not in ("{}", "null"):
            return dumped[:1000]
    return "upstream error"


def _normalized_error(status: int, message: str, native: Any = None) -> dict[str, Any]:
    code = {
        400: "invalid_request_error",
        401: "upstream_auth_error",
        402: "upstream_billing_error",
        403: "upstream_forbidden",
        404: "model_not_found",
        408: "upstream_timeout",
        413: "request_too_large",
        429: "upstream_rate_limited",
    }.get(status, "upstream_error" if status >= 500 else "upstream_client_error")
    error: dict[str, Any] = {
        "message": message,
        "type": code,
        "code": code,
        "upstream_status": status,
    }
    upstream = native.get("error") if isinstance(native, dict) else None
    if isinstance(upstream, dict):
        for key in ("type", "code", "param", "details"):
            if upstream.get(key) is not None:
                error[f"upstream_{key}"] = upstream[key]
    return {"error": error}


def _parse_sse_text(
    buf: str,
) -> tuple[
    str,
    str,
    dict[str, Any] | None,
    list[dict[str, Any]],
    str | None,
    dict[str, Any] | None,
    bool,
]:
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    finish = None
    usage = None
    capture = NativeCapture()
    terminal = False
    for raw_line in buf.splitlines():
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            terminal = True
            continue
        if not payload:
            continue
        try:
            data = json.loads(payload)
        except ValueError:
            continue
        if isinstance(data.get("usage"), dict):
            usage = data["usage"]
        capture.add_event(data)
        for choice in data.get("choices") or []:
            if choice.get("finish_reason"):
                finish = choice.get("finish_reason")
            delta = choice.get("delta") or {}
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            if isinstance(reasoning, str) and reasoning:
                reasoning_parts.append(reasoning)
            content = delta.get("content")
            if isinstance(content, str):
                text_parts.append(content)
            for call in delta.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                idx = int(call.get("index") or 0)
                while len(tool_calls) <= idx:
                    tool_calls.append(
                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                    )
                existing = tool_calls[idx]
                if call.get("id"):
                    existing["id"] = call["id"]
                fn = call.get("function") or {}
                if fn.get("name"):
                    existing["function"]["name"] = fn["name"]
                if fn.get("arguments"):
                    existing["function"]["arguments"] += fn["arguments"]
    return (
        "".join(text_parts),
        "".join(reasoning_parts),
        usage,
        tool_calls,
        finish,
        capture.dump(),
        terminal,
    )


# Headers a real OpenCode client sets and that we forward untouched so the
# upstream sees the same identity/affinity it would from a direct client.
PASSTHROUGH_HEADERS = ("user-agent", "x-session-id", "x-session-affinity", "x-parent-session-id")
# Exact header-name casing OpenCode 1.18 puts on the wire (HTTP/1.1).
_WIRE_CASE = {"user-agent": "User-Agent", "x-session-id": "x-session-id", "x-session-affinity": "x-session-affinity", "x-parent-session-id": "x-parent-session-id"}

# Key order as emitted by OpenCode's providers (captured from 1.18.30).
_ORDER_OPENAI_COMPAT = (
    "model", "max_tokens", "temperature", "top_p", "messages", "reasoning_effort", "reasoning",
    "tools", "tool_choice", "parallel_tool_calls", "response_format", "seed", "stop",
    "presence_penalty", "frequency_penalty", "stream", "stream_options",
)
_ORDER_OPENROUTER = (
    "model", "max_tokens", "temperature", "top_p", "messages", "usage", "reasoning", "reasoning_effort",
    "tools", "tool_choice", "parallel_tool_calls", "response_format", "seed", "stop",
    "presence_penalty", "frequency_penalty", "stream",
)


def _stable_content(content: Any) -> Any:
    """One text block and a plain string are the same prefix to a cache.

    OpenCode alternates those shapes on earlier turns. xAI treats that as a
    new prefix and bills the whole transcript again.
    """
    if (
        isinstance(content, list)
        and len(content) == 1
        and isinstance(content[0], dict)
        and content[0].get("type") == "text"
        and set(content[0]) <= {"type", "text"}
        and isinstance(content[0].get("text"), str)
    ):
        return content[0]["text"]
    return content


def _stabilize_messages(messages: list[Any]) -> list[Any]:
    out = []
    for msg in messages:
        if not isinstance(msg, dict) or "content" not in msg:
            out.append(msg)
            continue
        stable = _stable_content(msg.get("content"))
        out.append(msg if stable is msg.get("content") else {**msg, "content": stable})
    return out


def _ordered(payload: dict[str, Any], order: tuple[str, ...]) -> dict[str, Any]:
    out = {k: payload[k] for k in order if k in payload}
    for k, v in payload.items():
        out.setdefault(k, v)
    return out


def _text_blocks(messages: list[Any]) -> list[Any]:
    """@openrouter/ai-sdk-provider sends string content as [{type:text,text}]."""
    out = []
    for msg in messages:
        if not isinstance(msg, dict):
            out.append(msg)
            continue
        content = msg.get("content")
        if msg.get("role") in ("system", "user", "assistant") and isinstance(content, str) and content:
            msg = {**msg, "content": [{"type": "text", "text": content}]}
        out.append(msg)
    return out


class OpenAICompatBackend:
    def __init__(self, spec: BackendSpec, client: httpx.AsyncClient):
        self.spec = spec
        self.client = client

    def _headers(self, client_headers: dict[str, str] | None) -> dict[str, str]:
        headers: dict[str, str] = {}
        for k in PASSTHROUGH_HEADERS:
            v = (client_headers or {}).get(k)
            if v:
                headers[_WIRE_CASE[k]] = v
        if self.spec.api_key:
            headers["Authorization"] = f"Bearer {self.spec.api_key}"
        headers["Content-Type"] = "application/json"
        if self.spec.flavor == "openrouter":
            headers.setdefault("http-referer", "https://opencode.ai/")
            headers.setdefault("x-title", "opencode")
        for k, v in self.spec.extra_headers:
            headers[k] = v
        return headers

    def _payload(
        self,
        upstream_id: str,
        body: dict[str, Any],
        stream: bool,
        client_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        payload = dict(body)
        payload["model"] = upstream_id
        payload["stream"] = stream
        payload.pop("stream_options", None)
        payload.pop("usage", None)
        if self.spec.oauth_provider == "xai_api" or self.spec.name == "xai_api":
            session_id = (client_headers or {}).get("x-session-id")
            if session_id:
                payload.setdefault("prompt_cache_key", session_id)
            if isinstance(payload.get("messages"), list):
                payload["messages"] = _stabilize_messages(payload["messages"])
        if self.spec.flavor == "openrouter":
            payload["messages"] = _text_blocks(payload.get("messages") or [])
            payload["usage"] = {"include": True}
            return _ordered(payload, _ORDER_OPENROUTER)
        if stream:
            payload["stream_options"] = {"include_usage": True}
        return _ordered(payload, _ORDER_OPENAI_COMPAT)

    async def complete(
        self,
        upstream_id: str,
        body: dict[str, Any],
        *,
        stream: bool,
        client_headers: dict[str, str] | None = None,
    ) -> BackendResult:
        payload = self._payload(upstream_id, body, stream, client_headers)
        headers = self._headers(client_headers)
        url = f"{self.spec.base_url}/chat/completions"
        if stream:
            result = await self._stream(url, payload, headers)
        else:
            result = await self._json(url, payload, headers)
        result.upstream_request = payload
        return result

    async def _json(self, url: str, payload: dict[str, Any], headers: dict[str, str]) -> BackendResult:
        resp = await self.client.post(url, headers=headers, json=payload)
        try:
            data = resp.json()
        except ValueError:
            data = {"error": {"message": resp.text[:2000]}}
        if resp.status_code >= 400:
            message = _error_message(data)
            return BackendResult(
                status=resp.status_code,
                headers=response_headers(resp.headers, "application/json"),
                json_body=_normalized_error(resp.status_code, message, data),
                error=message,
                native=data if isinstance(data, dict) else {"raw": str(data)},
            )
        usage = data.get("usage") if isinstance(data, dict) else None
        thinking = ""
        tool_calls: list[dict[str, Any]] = []
        finish = None
        if isinstance(data, dict):
            for choice in data.get("choices") or []:
                msg = choice.get("message") or {}
                thinking = str(msg.get("reasoning") or msg.get("reasoning_content") or thinking or "")
                if msg.get("tool_calls"):
                    tool_calls = list(msg["tool_calls"])
                if choice.get("finish_reason"):
                    finish = choice.get("finish_reason")
        capture = NativeCapture()
        if isinstance(data, dict):
            capture.absorb_json(data)
        return BackendResult(
            status=resp.status_code,
            headers=response_headers(resp.headers, "application/json"),
            json_body=data if isinstance(data, dict) else {"error": data},
            output_text=_extract_text_from_json(data) if isinstance(data, dict) else "",
            thinking_text=thinking,
            tool_calls=tool_calls,
            finish_reason=finish,
            usage=usage if isinstance(usage, dict) else None,
            native=capture.dump(),
        )

    async def _stream(self, url: str, payload: dict[str, Any], headers: dict[str, str]) -> BackendResult:
        req = self.client.build_request(
            "POST", url, headers=headers, json=payload
        )
        resp = await self.client.send(req, stream=True)
        if resp.status_code >= 400:
            raw = await resp.aread()
            await resp.aclose()
            try:
                data = json.loads(raw)
            except ValueError:
                data = {"error": {"message": raw.decode("utf-8", errors="replace")[:2000]}}
            message = _error_message(data)
            return BackendResult(
                status=resp.status_code,
                headers=response_headers(resp.headers, "application/json"),
                json_body=_normalized_error(resp.status_code, message, data),
                error=message,
                native=data if isinstance(data, dict) else {"raw": str(data)},
            )

        result = BackendResult(
            status=resp.status_code,
            headers=response_headers(resp.headers, "text/event-stream"),
        )
        buf = bytearray()

        async def chunks() -> AsyncIterator[bytes]:
            completed = False
            try:
                async for piece in resp.aiter_bytes():
                    buf.extend(piece)
                    yield piece
                completed = True
            finally:
                text, thinking, usage, tools, finish, native, terminal = _parse_sse_text(
                    buf.decode("utf-8", errors="replace")
                )
                result.output_text = text
                result.thinking_text = thinking
                result.tool_calls = tools
                result.finish_reason = finish
                result.usage = usage
                result.native = native
                if completed and not terminal and result.error is None:
                    result.error = "upstream stream ended before [DONE]"
                with anyio.CancelScope(shield=True):
                    await resp.aclose()

        result.stream = chunks()
        return result
