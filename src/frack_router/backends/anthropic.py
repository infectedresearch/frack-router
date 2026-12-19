from __future__ import annotations

import codecs
import hashlib
import json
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

from ..client_identity import DEFAULT_CLAUDE_VERSION, claude_user_agent

CLAUDE_VERSION = DEFAULT_CLAUDE_VERSION
CLAUDE_UA = claude_user_agent(CLAUDE_VERSION)
CLAUDE_OAUTH_BETAS = "interleaved-thinking-2025-05-14"


def apply_claude_oauth(payload: dict[str, Any], version: str | None = None) -> None:
    """No-op in public API-key builds."""
    return None


def _with_cache(target: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    control = source.get("cache_control")
    if isinstance(control, dict) and control.get("type") == "ephemeral" and control.get("ttl") in (None, "5m", "1h"):
        target["cache_control"] = {
            k: v for k, v in control.items() if k in ("type", "ttl")
        }
    return target


def _cache_last(blocks: list[dict[str, Any]], source: dict[str, Any]) -> None:
    if blocks:
        _with_cache(blocks[-1], source)


# Anthropic only caches where the caller marks a breakpoint, and the caller is
# not always able to: OpenCode adds them per-provider, so a provider-agnostic
# model id (`auto`) arrives with none and every turn is billed uncached. The
# router knows the target is Anthropic even when the client does not, so it owns
# this. Four is Anthropic's maximum; we use at most three and never override a
# breakpoint the client supplied.
_CACHE_MIN_CHARS = 16_000  # ~4k tokens: above every model's minimum cacheable size


def has_cache_breakpoint(obj: Any) -> bool:
    if isinstance(obj, dict):
        return "cache_control" in obj or any(has_cache_breakpoint(v) for v in obj.values())
    if isinstance(obj, list):
        return any(has_cache_breakpoint(v) for v in obj)
    return False


def ensure_cache_breakpoints(payload: dict[str, Any]) -> int:
    """Mark a stable cacheable prefix. Returns how many breakpoints were added.

    Placed at the end of the system blocks, the tool definitions, and the final
    message. Each turn the last marker moves forward, so the previously cached
    prefix stays a prefix of the next request and is read rather than rewritten.
    """
    if has_cache_breakpoint(payload):
        return 0  # caller knows what it wants; do not second-guess it
    if len(json.dumps(payload, ensure_ascii=False)) < _CACHE_MIN_CHARS:
        return 0  # below the provider minimum, a breakpoint would do nothing
    marker = {"type": "ephemeral"}
    added = 0
    system = payload.get("system")
    if isinstance(system, list) and system and isinstance(system[-1], dict):
        system[-1]["cache_control"] = dict(marker)
        added += 1
    tools = payload.get("tools")
    if isinstance(tools, list) and tools and isinstance(tools[-1], dict):
        tools[-1]["cache_control"] = dict(marker)
        added += 1
    messages = payload.get("messages")
    if isinstance(messages, list) and messages:
        content = messages[-1].get("content") if isinstance(messages[-1], dict) else None
        if isinstance(content, list) and content and isinstance(content[-1], dict):
            content[-1]["cache_control"] = dict(marker)
            added += 1
    return added


def openai_to_anthropic(body: dict[str, Any], upstream_id: str) -> dict[str, Any]:
    system_parts: list[dict[str, Any]] = []
    converted: list[dict[str, Any]] = []
    for msg in body.get("messages") or []:
        role = msg.get("role")
        if role in ("system", "developer"):
            content = _openai_content_to_anthropic(msg.get("content"))
            blocks = content if isinstance(content, list) else ([{"type": "text", "text": content}] if content else [])
            _cache_last(blocks, msg)
            system_parts.extend(blocks)
            continue
        if role == "tool":
            converted.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": msg.get("tool_call_id") or "",
                            "content": _content_to_text(msg.get("content")),
                        }
                    ],
                }
            )
            _cache_last(converted[-1]["content"], msg)
            continue
        if role == "assistant":
            blocks: list[dict[str, Any]] = []
            content = _openai_content_to_anthropic(msg.get("content"))
            if isinstance(content, list):
                blocks.extend(content)
            elif content:
                blocks.append({"type": "text", "text": content})
            for call in msg.get("tool_calls") or []:
                fn = call.get("function") or {}
                raw_args = fn.get("arguments") or "{}"
                try:
                    parsed = json.loads(raw_args)
                except ValueError:
                    parsed = {"_raw": raw_args}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call.get("id") or "",
                        "name": fn.get("name") or "",
                        "input": parsed,
                    }
                )
                _cache_last(blocks, call)
            if not blocks:
                # Anthropic rejects empty assistant content; drop the turn.
                continue
            _cache_last(blocks, msg)
            converted.append({"role": "assistant", "content": blocks})
            continue
        content = _openai_content_to_anthropic(msg.get("content"))
        if content == "" or content == []:
            continue
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        _cache_last(content, msg)
        converted.append({"role": "user", "content": content})

    merged: list[dict[str, Any]] = []
    for msg in converted:
        if merged and merged[-1]["role"] == msg["role"]:
            merged[-1]["content"] = _concat_content(
                merged[-1]["content"], msg["content"]
            )
        else:
            merged.append(msg)
    if merged and merged[0]["role"] != "user":
        merged.insert(0, {"role": "user", "content": "(continue)"})
    if not merged:
        merged.append({"role": "user", "content": "(empty)"})

    tools = []
    for tool in body.get("tools") or []:
        fn = tool.get("function") or tool
        tools.append(
            {
                "name": fn.get("name"),
                "description": fn.get("description") or "",
                "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
            }
        )
        _with_cache(tools[-1], tool)

    # Same shape/order as @ai-sdk/anthropic (what OpenCode uses natively):
    # model, max_tokens, temperature, top_p, stop_sequences, system[], messages[], tools, tool_choice, stream
    for msg in merged:
        if isinstance(msg.get("content"), str):
            msg["content"] = [{"type": "text", "text": msg["content"]}]
    max_tokens = body.get("max_tokens") or body.get("max_completion_tokens") or 8192
    payload: dict[str, Any] = {"model": upstream_id, "max_tokens": int(max_tokens)}
    if body.get("temperature") is not None:
        payload["temperature"] = body["temperature"]
    if body.get("top_p") is not None:
        payload["top_p"] = body["top_p"]
    if body.get("stop"):
        payload["stop_sequences"] = (
            body["stop"] if isinstance(body["stop"], list) else [body["stop"]]
        )
    if system_parts:
        payload["system"] = system_parts
    payload["messages"] = merged
    if tools:
        payload["tools"] = tools
    choice = body.get("tool_choice")
    if tools and choice is not None:
        if choice == "none":
            payload.pop("tools", None)
        elif choice == "required":
            payload["tool_choice"] = {"type": "any"}
        elif isinstance(choice, dict) and (choice.get("function") or {}).get("name"):
            payload["tool_choice"] = {"type": "tool", "name": choice["function"]["name"]}
        else:
            payload["tool_choice"] = {"type": "auto"}
        if body.get("parallel_tool_calls") is False and "tool_choice" in payload:
            payload["tool_choice"]["disable_parallel_tool_use"] = True
    elif tools:
        payload["tool_choice"] = {"type": "auto"}
    thinking = _capture_thinking(body)
    if thinking:
        payload["thinking"] = thinking
    effort = body.get("effort")
    if effort in ("low", "medium", "high", "xhigh", "max"):
        payload["output_config"] = {"effort": effort}
    payload["stream"] = bool(body.get("stream"))
    return payload


def _capture_thinking(body: dict[str, Any]) -> dict[str, Any] | None:
    thinking = body.get("thinking")
    reasoning = body.get("reasoning")
    if thinking is False or thinking == "disabled":
        return {"type": "disabled"}
    if isinstance(thinking, dict):
        return dict(thinking)
    if isinstance(reasoning, dict) and reasoning.get("type") in ("adaptive", "enabled", "disabled"):
        return {k: v for k, v in reasoning.items() if k != "effort"}
    return None


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(str(block.get("text") or ""))
                elif "text" in block:
                    parts.append(str(block["text"]))
        return "".join(parts)
    return str(content)


def _openai_content_to_anthropic(content: Any) -> Any:
    if isinstance(content, str) or content is None:
        return content or ""
    if not isinstance(content, list):
        return str(content)
    blocks = []
    for block in content:
        if isinstance(block, str):
            blocks.append({"type": "text", "text": block})
            continue
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype in ("text", None) and "text" in block:
            blocks.append(_with_cache({"type": "text", "text": block.get("text") or ""}, block))
        elif btype == "image_url":
            url = (block.get("image_url") or {}).get("url") or ""
            if url.startswith("data:"):
                header, _, data = url.partition(",")
                media = "image/png"
                if "image/" in header:
                    media = header.split("data:")[1].split(";")[0]
                blocks.append(
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": media, "data": data},
                    }
                )
            else:
                blocks.append(
                    {
                        "type": "image",
                        "source": {"type": "url", "url": url},
                    }
                )
        else:
            blocks.append(block)
    return blocks or ""


def _concat_content(a: Any, b: Any) -> Any:
    if isinstance(a, str) and isinstance(b, str):
        return a + "\n" + b
    la = a if isinstance(a, list) else [{"type": "text", "text": a}]
    lb = b if isinstance(b, list) else [{"type": "text", "text": b}]
    return la + lb


def anthropic_json_to_openai(data: dict[str, Any], requested_model: str) -> dict[str, Any]:
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_calls = []
    for block in data.get("content") or []:
        if block.get("type") == "text":
            text_parts.append(block.get("text") or "")
        elif block.get("type") == "thinking":
            thinking_parts.append(str(block.get("thinking") or block.get("text") or ""))
        elif block.get("type") == "tool_use":
            tool_calls.append(
                {
                    "id": block.get("id"),
                    "type": "function",
                    "function": {
                        "name": block.get("name"),
                        "arguments": json.dumps(block.get("input") or {}),
                    },
                }
            )
    stop = data.get("stop_reason")
    finish = {"end_turn": "stop", "max_tokens": "length", "tool_use": "tool_calls", "stop_sequence": "stop"}.get(
        stop, stop
    )
    message: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(text_parts) or (None if tool_calls else ""),
    }
    if thinking_parts:
        message["reasoning"] = "".join(thinking_parts)
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": data.get("id") or "chatcmpl-anthropic",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": requested_model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": _usage(data.get("usage") or {}),
    }


def _usage(u: dict[str, Any], prompt_override: int | None = None) -> dict[str, Any]:
    cached = int(u.get("cache_read_input_tokens") or 0)
    uncached = int(u.get("input_tokens") or 0)
    created = int(u.get("cache_creation_input_tokens") or 0)
    prompt = uncached + cached + created
    if prompt_override is not None:
        prompt = prompt_override
    completion = int(u.get("output_tokens") or 0)
    out: dict[str, Any] = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }
    if any(k in u for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")):
        out["prompt_tokens_details"] = {
            "cached_tokens": cached,
            "cache_creation_tokens": created,
            "uncached_tokens": uncached,
        }
    details = u.get("output_tokens_details") or {}
    thinking = None
    if isinstance(details, dict):
        thinking = details.get("thinking_tokens") or details.get("reasoning_tokens")
    if thinking:
        out["reasoning_tokens"] = int(thinking)
        out["completion_tokens_details"] = {"reasoning_tokens": int(thinking)}
    return out


_SAMPLING_PARAMS = ("temperature", "top_p", "top_k")


def _deprecated_sampling_param(error: str | None) -> str | None:
    if not error:
        return None
    low = error.lower()
    if "deprecated" not in low and "not supported" not in low and "cannot be used" not in low:
        return None
    for param in _SAMPLING_PARAMS:
        if (
            f"`{param}`" in low
            or f"'{param}'" in low
            or f'"{param}"' in low
            or low.startswith(param + " ")
        ):
            return param
    return None


class AnthropicBackend:
    def __init__(self, spec: BackendSpec, client: httpx.AsyncClient, oauth: OauthStore | None = None,
                 identity=None):
        self.spec = spec
        self.client = client
        self.oauth = oauth
        self.identity = identity
        self._unsupported_params: dict[str, set[str]] = {}

    async def _headers(self, client_headers: dict[str, str] | None) -> dict[str, str]:
        headers: dict[str, str] = {}
        for k in PASSTHROUGH_HEADERS:
            v = (client_headers or {}).get(k)
            if v:
                headers[_WIRE_CASE[k]] = v
        oauth = self.spec.auth == "oauth"
        if not oauth:
            headers["x-api-key"] = self.spec.api_key
            headers["anthropic-beta"] = (
                "interleaved-thinking-2025-05-14,fine-grained-tool-streaming-2025-05-14"
            )
        else:
            if not self.oauth:
                raise OauthError("oauth store missing for anthropic")
            token = await self.oauth.access_token(self.spec.oauth_provider or "anthropic")
            headers["Authorization"] = f"Bearer {token.access}"
            headers["anthropic-beta"] = CLAUDE_OAUTH_BETAS
            version = self.identity.claude_version if self.identity else CLAUDE_VERSION
            headers["User-Agent"] = claude_user_agent(version)
            headers["x-app"] = "cli"
            headers["anthropic-dangerous-direct-browser-access"] = "true"
        headers["anthropic-version"] = "2023-06-01"
        headers["Content-Type"] = "application/json"
        for k, v in self.spec.extra_headers:
            headers[k] = v
        return headers

    async def complete(
        self,
        upstream_id: str,
        body: dict[str, Any],
        *,
        stream: bool,
        client_headers: dict[str, str] | None = None,
    ) -> BackendResult:
        payload = openai_to_anthropic(body, upstream_id)
        payload["stream"] = stream
        if self.spec.auth == "oauth":
            version = self.identity.claude_version if self.identity else None
            apply_claude_oauth(payload, version)
        # After apply_claude_oauth, which rewrites the system blocks.
        ensure_cache_breakpoints(payload)
        try:
            headers = await self._headers(client_headers)
        except OauthError as exc:
            return BackendResult(
                status=502,
                headers={"content-type": "application/json"},
                json_body=_normalized_error(502, str(exc)),
                error=str(exc),
            )
        url = f"{self.spec.base_url}/v1/messages"
        if self.spec.auth == "oauth":
            url += "?beta=true"
        for param in self._unsupported_params.get(upstream_id, ()):
            payload.pop(param, None)
        requested = body.get("model") or upstream_id
        for _ in range(len(_SAMPLING_PARAMS) + 1):
            if stream:
                result = await self._stream(url, payload, requested, headers)
            else:
                result = await self._json(url, payload, requested, headers)
            if result.status == 400:
                bad = _deprecated_sampling_param(result.error)
                if bad and bad in payload:
                    self._unsupported_params.setdefault(upstream_id, set()).add(bad)
                    payload.pop(bad, None)
                    continue
            break
        result.upstream_request = payload
        return result

    async def _json(
        self, url: str, payload: dict[str, Any], requested_model: str, headers: dict[str, str]
    ) -> BackendResult:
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
        openai = anthropic_json_to_openai(data, requested_model)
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
        self, url: str, payload: dict[str, Any], requested_model: str, headers: dict[str, str]
    ) -> BackendResult:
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

        async def chunks() -> AsyncIterator[bytes]:
            parser = _AnthropicSSE(requested_model)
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


class _AnthropicSSE:
    def __init__(self, model: str):
        self.model = model
        self.buf = ""
        self.msg_id = "chatcmpl-anthropic"
        self.output_text = ""
        self.thinking_text = ""
        self.tool_calls: list[dict[str, Any]] = []
        self.finish_reason: str | None = None
        self.usage: dict[str, Any] | None = None
        self._tool_index = -1
        self._sent_role = False
        self._done = False
        self._prompt_tokens = 0
        self._raw_usage: dict[str, Any] = {}
        self.error: str | None = None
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
            event = self._parse_event(raw)
            if event:
                out.extend(self._handle(event))
        return out

    def finish(self) -> list[bytes]:
        self.buf += self._decoder.decode(b"", final=True)
        self.buf = self.buf.replace("\r\n", "\n")
        out = self._drain()
        if self.buf.strip():
            event = self._parse_event(self.buf)
            self.buf = ""
            if event:
                out.extend(self._handle(event))
        if self._done:
            return out
        self.error = "upstream stream ended before message_stop"
        self._done = True
        out.append(self._error_chunk(self.error, "upstream_stream_error"))
        return out

    def _parse_event(self, raw: str) -> dict[str, Any] | None:
        data_lines = []
        for line in raw.splitlines():
            if line.startswith("data:"):
                data_lines.append(line[5:].strip())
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
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish,
                }
            ],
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

    def _handle(self, event: dict[str, Any]) -> list[bytes]:
        self.capture.add_event(event)
        etype = event.get("type")
        out: list[bytes] = []
        if etype == "message_start":
            msg = event.get("message") or {}
            self.msg_id = msg.get("id") or self.msg_id
            usage = msg.get("usage") or {}
            if usage:
                self._raw_usage.update(usage)
                self.usage = _usage(usage)
                self._prompt_tokens = self.usage["prompt_tokens"]
            if not self._sent_role:
                out.extend(self._role())
        elif etype == "content_block_start":
            block = event.get("content_block") or {}
            if block.get("type") == "thinking":
                text = str(block.get("thinking") or block.get("text") or "")
                if text:
                    self.thinking_text += text
            elif block.get("type") == "tool_use":
                self._tool_index += 1
                self.tool_calls.append(
                    {
                        "id": block.get("id"),
                        "type": "function",
                        "function": {"name": block.get("name"), "arguments": ""},
                    }
                )
                out.append(
                    self._chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": self._tool_index,
                                    "id": block.get("id"),
                                    "type": "function",
                                    "function": {
                                        "name": block.get("name"),
                                        "arguments": "",
                                    },
                                }
                            ]
                        }
                    )
                )
        elif etype == "content_block_delta":
            delta = event.get("delta") or {}
            if delta.get("type") == "text_delta":
                text = delta.get("text") or ""
                self.output_text += text
                out.append(self._chunk({"content": text}))
            elif delta.get("type") == "thinking_delta":
                text = str(delta.get("thinking") or delta.get("text") or "")
                self.thinking_text += text
                if text:
                    out.extend(self._role())
                    out.append(self._chunk({"reasoning_content": text}))
            elif delta.get("type") == "input_json_delta":
                piece = delta.get("partial_json") or ""
                if self.tool_calls:
                    self.tool_calls[max(self._tool_index, 0)]["function"]["arguments"] += piece
                out.append(
                    self._chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": max(self._tool_index, 0),
                                    "function": {
                                        "arguments": piece
                                    },
                                }
                            ]
                        }
                    )
                )
        elif etype == "error":
            err = event.get("error") or {}
            self.error = str(err.get("message") or err.get("type") or "upstream error")[:1000]
            self._done = True
            out.append(
                self._error_chunk(
                    self.error,
                    str(err.get("type") or "upstream_error"),
                    err.get("code"),
                )
            )
        elif etype == "message_delta":
            usage = event.get("usage") or {}
            if usage:
                self._raw_usage.update(usage)
                self.usage = _usage(self._raw_usage)
            stop = (event.get("delta") or {}).get("stop_reason")
            finish = {
                "end_turn": "stop",
                "max_tokens": "length",
                "tool_use": "tool_calls",
                "stop_sequence": "stop",
            }.get(stop, stop)
            self.finish_reason = finish
            out.append(self._chunk({}, finish=finish))
        elif etype == "message_stop":
            self._done = True
            out.append(b"data: [DONE]\n\n")
        return out
