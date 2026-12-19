from __future__ import annotations

import codecs
import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

import anyio
import httpx

from ..config import BackendSpec
from ..oauth import OauthError, OauthStore
from .base import BackendResult, NativeCapture, response_headers
from .openai_compat import (
    _WIRE_CASE,
    PASSTHROUGH_HEADERS,
    _error_message,
    _normalized_error,
)

log = logging.getLogger("frack_router.responses")
_CODEX_FIELDS = (
    "model",
    "input",
    "instructions",
    "tools",
    "tool_choice",
    "temperature",
    "reasoning",
    "prompt_cache_key",
    "stream",
    "store",
)


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") in ("text", None) and "text" in block:
                parts.append(str(block.get("text") or ""))
        return "".join(parts)
    return str(content)


def chat_to_responses(body: dict[str, Any], upstream_id: str) -> dict[str, Any]:
    instructions: list[str] = []
    items: list[dict[str, Any]] = []
    for msg in body.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role in ("system", "developer"):
            text = _text(msg.get("content"))
            if text:
                instructions.append(text)
            continue
        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": msg.get("tool_call_id") or "",
                    "output": _text(msg.get("content")),
                }
            )
            continue
        if role == "assistant":
            text = _text(msg.get("content"))
            if text:
                items.append({"role": "assistant", "content": text})
            for call in msg.get("tool_calls") or []:
                fn = call.get("function") or {}
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call.get("id") or "",
                        "name": fn.get("name") or "",
                        "arguments": fn.get("arguments") or "{}",
                    }
                )
            continue
        content = msg.get("content")
        if isinstance(content, str) or content is None:
            items.append({"role": "user", "content": content or ""})
        else:
            items.append({"role": "user", "content": _text(content)})

    payload: dict[str, Any] = {"model": upstream_id, "input": items or " "}
    if instructions:
        payload["instructions"] = "\n\n".join(instructions)
    tools = []
    for tool in body.get("tools") or []:
        fn = tool.get("function") or tool
        tools.append(
            {
                "type": "function",
                "name": fn.get("name"),
                "description": fn.get("description") or "",
                "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
            }
        )
    if tools:
        payload["tools"] = tools
        choice = body.get("tool_choice")
        if choice == "none":
            payload.pop("tools", None)
        elif choice == "required":
            payload["tool_choice"] = "required"
        elif isinstance(choice, dict) and (choice.get("function") or {}).get("name"):
            payload["tool_choice"] = {
                "type": "function",
                "name": choice["function"]["name"],
            }
    if body.get("temperature") is not None:
        payload["temperature"] = body["temperature"]
    if body.get("max_tokens") is not None:
        try:
            payload["max_output_tokens"] = int(body["max_tokens"])
        except (TypeError, ValueError):
            pass
    reasoning = _responses_reasoning(body)
    if reasoning:
        payload["reasoning"] = reasoning
    payload["stream"] = bool(body.get("stream"))
    payload["store"] = False
    return payload


def _responses_reasoning(body: dict[str, Any]) -> dict[str, Any] | None:
    out: dict[str, Any] = {}
    reasoning = body.get("reasoning")
    if isinstance(reasoning, dict):
        out.update({k: v for k, v in reasoning.items() if v is not None})
    elif isinstance(reasoning, str) and reasoning:
        out["effort"] = reasoning
    effort = body.get("reasoning_effort")
    if effort and "effort" not in out:
        out["effort"] = effort
    return out or None


def _usage(raw: dict[str, Any] | None) -> dict[str, Any] | None:
    if not raw:
        return None
    prompt = int(raw.get("input_tokens") or raw.get("prompt_tokens") or 0)
    completion = int(raw.get("output_tokens") or raw.get("completion_tokens") or 0)
    details = raw.get("input_tokens_details") or raw.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    out = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }
    if cached is not None:
        out["prompt_tokens_details"] = {
            "cached_tokens": int(cached),
            "uncached_tokens": max(0, prompt - int(cached)),
        }
    details_out = raw.get("output_tokens_details") or raw.get("completion_tokens_details") or {}
    reasoning = None
    if isinstance(details_out, dict):
        reasoning = details_out.get("reasoning_tokens")
    if reasoning is None:
        reasoning = raw.get("reasoning_tokens")
    if reasoning:
        out["reasoning_tokens"] = int(reasoning)
        out["completion_tokens_details"] = {"reasoning_tokens": int(reasoning)}
    return out


def _reasoning_from_item(item: dict[str, Any]) -> str:
    parts: list[str] = []
    for summary in item.get("summary") or []:
        if isinstance(summary, dict) and summary.get("text"):
            parts.append(str(summary["text"]))
        elif isinstance(summary, str):
            parts.append(summary)
    for block in item.get("content") or []:
        if isinstance(block, dict) and block.get("type") in ("reasoning_text", "output_text", "text"):
            parts.append(str(block.get("text") or ""))
        elif isinstance(block, str):
            parts.append(block)
    if item.get("text"):
        parts.append(str(item["text"]))
    return "".join(parts)


def responses_json_to_openai(data: dict[str, Any], requested_model: str) -> dict[str, Any]:
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_calls = []
    for item in data.get("output") or []:
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype == "message":
            for block in item.get("content") or []:
                if isinstance(block, dict) and block.get("type") in ("output_text", "text"):
                    text_parts.append(str(block.get("text") or ""))
        elif itype == "reasoning":
            thinking_parts.append(_reasoning_from_item(item))
        elif itype == "function_call":
            tool_calls.append(
                {
                    "id": item.get("call_id") or item.get("id"),
                    "type": "function",
                    "function": {
                        "name": item.get("name") or "",
                        "arguments": item.get("arguments") or "{}",
                    },
                }
            )
        elif itype == "output_text":
            text_parts.append(str(item.get("text") or ""))
    message: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(text_parts) or (None if tool_calls else ""),
    }
    thinking = "".join(thinking_parts)
    if thinking:
        message["reasoning"] = thinking
    if tool_calls:
        message["tool_calls"] = tool_calls
    finish = "tool_calls" if tool_calls else "stop"
    status = data.get("status")
    if status == "incomplete":
        finish = "length"
    return {
        "id": data.get("id") or "chatcmpl-responses",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": requested_model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": _usage(data.get("usage")) or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


class ResponsesBackend:
    def __init__(self, spec: BackendSpec, client: httpx.AsyncClient, oauth: OauthStore | None = None,
                 identity=None):
        self.spec = spec
        self.client = client
        self.oauth = oauth
        self.identity = identity

    async def complete(
        self,
        upstream_id: str,
        body: dict[str, Any],
        *,
        stream: bool,
        client_headers: dict[str, str] | None = None,
    ) -> BackendResult:
        try:
            headers = await self._headers(client_headers)
        except OauthError as exc:
            return BackendResult(
                status=502,
                headers={"content-type": "application/json"},
                json_body=_normalized_error(502, str(exc)),
                error=str(exc),
            )
        payload = chat_to_responses(body, upstream_id)
        payload["stream"] = stream
        if self.spec.flavor == "codex":
            session_id = (client_headers or {}).get("x-session-id")
            if session_id:
                payload["prompt_cache_key"] = session_id
            payload = {k: payload[k] for k in _CODEX_FIELDS if k in payload}
        url = f"{self.spec.base_url}/responses"
        requested = body.get("model") or upstream_id
        if stream:
            result = await self._stream(url, headers, payload, requested)
        else:
            result = await self._json(url, headers, payload, requested)
        result.upstream_request = payload
        return result

    async def _headers(self, client_headers: dict[str, str] | None) -> dict[str, str]:
        headers: dict[str, str] = {}
        for k in PASSTHROUGH_HEADERS:
            v = (client_headers or {}).get(k)
            if v:
                headers[_WIRE_CASE[k]] = v
        if self.spec.auth == "oauth":
            if not self.oauth:
                raise OauthError(f"oauth store missing for {self.spec.name}")
            token = await self.oauth.access_token(self.spec.oauth_provider or self.spec.name)
            headers["Authorization"] = f"Bearer {token.access}"
            for k, v in token.extra_headers:
                headers[k] = v
        elif self.spec.api_key:
            headers["Authorization"] = f"Bearer {self.spec.api_key}"
        headers["Content-Type"] = "application/json"
        for k, v in self.spec.extra_headers:
            headers[k] = v
        if self.identity and (self.spec.oauth_provider == "xai" or self.spec.name == "xai"):
            headers["x-grok-client-version"] = self.identity.grok_version
        if self.spec.flavor == "codex" and (client_headers or {}).get("x-session-id"):
            headers["session-id"] = client_headers["x-session-id"]
        return headers

    async def _json(
        self, url: str, headers: dict[str, str], payload: dict[str, Any], requested_model: str
    ) -> BackendResult:
        resp = await self.client.post(url, headers=headers, json=payload)
        try:
            data = resp.json()
        except ValueError:
            data = {"error": {"message": resp.text[:2000]}}
        if resp.status_code >= 400:
            message = _error_message(data)
            log.warning("upstream %s %s: %s", resp.status_code, url, message)
            return BackendResult(
                status=resp.status_code,
                headers=response_headers(resp.headers, "application/json"),
                json_body=_normalized_error(resp.status_code, message, data),
                error=message,
                native=data if isinstance(data, dict) else {"raw": str(data)},
            )
        openai = responses_json_to_openai(data if isinstance(data, dict) else {}, requested_model)
        message = openai["choices"][0]["message"]
        capture = NativeCapture()
        if isinstance(data, dict):
            capture.absorb_json(data)
        return BackendResult(
            status=resp.status_code,
            headers=response_headers(resp.headers, "application/json"),
            json_body=openai,
            output_text=(message.get("content") or "") or "",
            thinking_text=str(message.get("reasoning") or ""),
            usage=openai.get("usage"),
            native=capture.dump(),
        )

    async def _stream(
        self, url: str, headers: dict[str, str], payload: dict[str, Any], requested_model: str
    ) -> BackendResult:
        req = self.client.build_request("POST", url, headers=headers, json=payload)
        resp = await self.client.send(req, stream=True)
        if resp.status_code >= 400:
            raw = await resp.aread()
            await resp.aclose()
            try:
                data = json.loads(raw)
            except ValueError:
                data = {"error": {"message": raw.decode("utf-8", errors="replace")[:2000]}}
            message = _error_message(data)
            log.warning("upstream %s %s: %s", resp.status_code, url, message)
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

        async def chunks() -> AsyncIterator[bytes]:
            parser = _ResponsesSSE(requested_model)
            try:
                async for piece in resp.aiter_bytes():
                    for out in parser.feed(piece):
                        yield out
                for out in parser.finish():
                    yield out
            finally:
                result.output_text = parser.output_text
                result.thinking_text = parser.thinking_text
                result.tool_calls = parser.tool_calls
                result.finish_reason = parser.finish_reason
                result.usage = parser.usage
                result.native = parser.capture.dump()
                if parser.error:
                    result.error = parser.error
                with anyio.CancelScope(shield=True):
                    await resp.aclose()

        result.stream = chunks()
        return result


class _ResponsesSSE:
    def __init__(self, model: str):
        self.model = model
        self.buf = ""
        self.msg_id = "chatcmpl-responses"
        self.output_text = ""
        self.thinking_text = ""
        self.tool_calls: list[dict[str, Any]] = []
        self.finish_reason: str | None = None
        self.usage: dict[str, Any] | None = None
        self.error: str | None = None
        self._sent_role = False
        self._done = False
        self._tools: dict[str, int] = {}
        self._tool_index = -1
        self._sent_tool_header: set[int] = set()
        self._sent_tool_args: dict[int, str] = {}
        self.capture = NativeCapture()
        self._decoder = codecs.getincrementaldecoder("utf-8")()

    def feed(self, piece: bytes) -> list[bytes]:
        self.buf += self._decoder.decode(piece)
        self.buf = self.buf.replace("\r\n", "\n")
        return self._drain()

    def _drain(self) -> list[bytes]:
        out: list[bytes] = []
        while "\n\n" in self.buf:
            raw, self.buf = self.buf.split("\n\n", 1)
            event = self._parse(raw)
            if event:
                out.extend(self._handle(event))
        return out

    def finish(self) -> list[bytes]:
        self.buf += self._decoder.decode(b"", final=True)
        self.buf = self.buf.replace("\r\n", "\n")
        out = self._drain()
        if self.buf.strip():
            event = self._parse(self.buf)
            self.buf = ""
            if event:
                out.extend(self._handle(event))
        if self._done:
            return out
        self.error = "upstream stream ended before a terminal response event"
        self._done = True
        out.append(self._error_chunk(self.error, "upstream_stream_error"))
        return out

    def _parse(self, raw: str) -> dict[str, Any] | None:
        data_lines = []
        for line in raw.splitlines():
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload and payload != "[DONE]":
                    data_lines.append(payload)
        if not data_lines:
            return None
        try:
            return json.loads("\n".join(data_lines))
        except ValueError:
            return None

    def _chunk(self, delta: dict[str, Any], finish: str | None = None) -> bytes:
        body = {
            "id": self.msg_id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": self.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        if self.usage and finish:
            body["usage"] = self.usage
        return f"data: {json.dumps(body)}\n\n".encode()

    def _error_chunk(self, message: str, error_type: str, code: Any = None) -> bytes:
        error = {"message": message, "type": error_type, "code": code or error_type}
        return f"data: {json.dumps({'error': error})}\n\n".encode()

    def _role(self) -> list[bytes]:
        if self._sent_role:
            return []
        self._sent_role = True
        return [self._chunk({"role": "assistant"})]

    def _tool_idx(self, item_id: str) -> int:
        if item_id not in self._tools:
            self._tool_index += 1
            self._tools[item_id] = self._tool_index
        return self._tools[item_id]

    def _ensure_tool(self, idx: int) -> dict[str, Any]:
        while len(self.tool_calls) <= idx:
            self.tool_calls.append(
                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
            )
        return self.tool_calls[idx]

    def _remember_tool(self, item: dict[str, Any]) -> int:
        idx = self._tool_idx(str(item.get("id") or item.get("call_id") or idx_key(item)))
        call = self._ensure_tool(idx)
        call["id"] = item.get("call_id") or item.get("id") or call["id"]
        name = item.get("name")
        if name:
            call["function"]["name"] = name
        args = item.get("arguments")
        if isinstance(args, str) and args:
            call["function"]["arguments"] = args
        return idx

    def _append_tool_args(self, idx: int, delta: str) -> None:
        if not delta:
            return
        call = self._ensure_tool(idx)
        call["function"]["arguments"] += delta

    def _set_tool_args(self, idx: int, args: str) -> None:
        call = self._ensure_tool(idx)
        if args and (not call["function"]["arguments"] or args.startswith(call["function"]["arguments"])):
            call["function"]["arguments"] = args

    def _flush_unsent_tool(self, idx: int) -> list[bytes]:
        """Emit any tool header or argument suffix that only arrived on `.done`.

        Live Codex responses (e.g. rollout 635e16d6fad4) frequently send
        `output_item.added` with `arguments: ""` followed directly by
        `function_call_arguments.done` with no `.delta` events in between.
        """
        call = self._ensure_tool(idx)
        full = call["function"]["arguments"] or ""
        sent = self._sent_tool_args.get(idx, "")
        out: list[bytes] = []
        if idx not in self._sent_tool_header and (call["id"] or call["function"]["name"]):
            self._sent_tool_header.add(idx)
            self._sent_tool_args[idx] = full
            out.extend(self._role())
            out.append(
                self._chunk(
                    {
                        "tool_calls": [
                            {
                                "index": idx,
                                "id": call["id"],
                                "type": "function",
                                "function": {"name": call["function"]["name"], "arguments": full},
                            }
                        ]
                    }
                )
            )
            return out
        if full and full != sent and full.startswith(sent):
            self._sent_tool_args[idx] = full
            out.extend(self._role())
            out.append(self._chunk({"tool_calls": [{"index": idx, "function": {"arguments": full[len(sent):]}}]}))
        return out

    def _add_thinking(self, text: str) -> None:
        if not text:
            return
        if not self.thinking_text:
            self.thinking_text = text
            return
        if text in self.thinking_text:
            return
        if self.thinking_text in text:
            self.thinking_text = text
            return
        self.thinking_text += text

    def _handle(self, event: dict[str, Any]) -> list[bytes]:
        self.capture.add_event(event)
        etype = event.get("type") or ""
        out: list[bytes] = []
        resp = event.get("response") if isinstance(event.get("response"), dict) else None
        if resp and resp.get("id"):
            self.msg_id = resp["id"]
        if resp and isinstance(resp.get("usage"), dict):
            self.usage = _usage(resp["usage"])
        if etype in (
            "response.output_text.delta",
            "response.reasoning_text.delta",
            "response.reasoning_summary_text.delta",
            "response.reasoning_summary_part.added",
        ):
            text = _event_text(event)
            if etype == "response.output_text.delta" and text:
                self.output_text += text
                out.extend(self._role())
                out.append(self._chunk({"content": text}))
            elif text:
                self._add_thinking(text)
                out.extend(self._role())
                out.append(self._chunk({"reasoning_content": text}))
        elif etype == "response.output_text.done":
            full_text = event.get("text")
            if isinstance(full_text, str) and full_text.startswith(self.output_text) and len(full_text) > len(self.output_text):
                missing = full_text[len(self.output_text):]
                self.output_text = full_text
                out.extend(self._role())
                out.append(self._chunk({"content": missing}))
        elif etype in ("response.output_item.added", "response.output_item.done"):
            item = event.get("item") or {}
            if item.get("type") == "reasoning":
                self._add_thinking(_reasoning_from_item(item))
            if item.get("type") == "function_call":
                idx = self._remember_tool(item)
                if etype == "response.output_item.added":
                    call = self.tool_calls[idx]
                    init_args = item.get("arguments") or ""
                    self._sent_tool_header.add(idx)
                    self._sent_tool_args[idx] = init_args if isinstance(init_args, str) else ""
                    out.extend(self._role())
                    out.append(
                        self._chunk(
                            {
                                "tool_calls": [
                                    {
                                        "index": idx,
                                        "id": call["id"],
                                        "type": "function",
                                        "function": {
                                            "name": call["function"]["name"],
                                            "arguments": init_args,
                                        },
                                    }
                                ]
                            }
                        )
                    )
                else:
                    out.extend(self._flush_unsent_tool(idx))
        elif etype == "response.function_call_arguments.delta":
            item_id = str(event.get("item_id") or event.get("output_index") or "tool")
            idx = self._tool_idx(item_id)
            delta = event.get("delta") or ""
            delta_str = delta if isinstance(delta, str) else str(delta)
            self._append_tool_args(idx, delta_str)
            self._sent_tool_args[idx] = self._sent_tool_args.get(idx, "") + delta_str
            out.append(self._chunk({"tool_calls": [{"index": idx, "function": {"arguments": delta}}]}))
        elif etype == "response.function_call_arguments.done":
            item_id = str(event.get("item_id") or event.get("output_index") or "tool")
            idx = self._tool_idx(item_id)
            args = event.get("arguments")
            if isinstance(args, str) and args:
                self._set_tool_args(idx, args)
                out.extend(self._flush_unsent_tool(idx))
        elif etype in ("response.completed", "response.incomplete", "response.failed"):
            if resp and isinstance(resp.get("usage"), dict):
                self.usage = _usage(resp["usage"])
            finish = "stop"
            if etype == "response.incomplete":
                finish = "length"
            if etype == "response.failed":
                err = (resp or {}).get("error") or event.get("error") or {}
                self.error = str(err.get("message") or err.get("code") or "upstream error")[:1000]
                out.append(
                    self._error_chunk(
                        self.error,
                        str(err.get("type") or "upstream_error"),
                        err.get("code"),
                    )
                )
                self._done = True
                return out
            if self._tools and finish == "stop":
                finish = "tool_calls"
            self.finish_reason = finish
            out.append(self._chunk({}, finish=finish))
            out.append(b"data: [DONE]\n\n")
            self._done = True
        elif etype == "error":
            err = event.get("error") or {}
            self.error = str(err.get("message") or "upstream error")[:1000]
            out.append(
                self._error_chunk(
                    self.error,
                    str(err.get("type") or "upstream_error"),
                    err.get("code"),
                )
            )
            self._done = True
        return out


def idx_key(item: dict[str, Any]) -> str:
    return str(item.get("name") or "tool")


def _event_text(event: dict[str, Any]) -> str:
    delta = event.get("delta")
    if isinstance(delta, str):
        return delta
    if isinstance(delta, dict):
        return str(delta.get("text") or delta.get("delta") or "")
    part = event.get("part")
    if isinstance(part, dict) and part.get("text"):
        return str(part["text"])
    return str(delta or "")
