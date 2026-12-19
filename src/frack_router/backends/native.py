"""Native wire relay: observe for accounting, never translate client content."""
from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

import anyio
import httpx

from ..oauth import OauthError
from .anthropic import (
    _AnthropicSSE,
    anthropic_json_to_openai,
    apply_claude_oauth,
    ensure_cache_breakpoints,
)
from .anthropic import _usage as anthropic_usage
from .base import BackendResult, NativeCapture, response_headers
from .openai_compat import _error_message
from .responses import _ResponsesSSE, responses_json_to_openai
from .responses import _usage as responses_usage


async def complete_native(backend, model: str, body: dict[str, Any], headers) -> BackendResult:
    anthropic = backend.spec.type == "anthropic"
    payload = deepcopy(body)
    payload["model"] = model
    requested_stream = bool(payload.get("stream"))
    try:
        request_headers = await backend._headers(headers)
    except OauthError as exc:
        return BackendResult(
            status=502,
            json_body={"error": {"type": "authentication_error", "message": str(exc)}},
            error=str(exc),
        )
    if anthropic:
        # Native clients usually supply their own breakpoints; this is a no-op
        # when they do, and prevents a silent uncached burn when they do not.
        ensure_cache_breakpoints(payload)
        if (headers or {}).get("anthropic-beta"):
            betas = request_headers.get("anthropic-beta", "").split(",")
            betas.extend(headers["anthropic-beta"].split(","))
            request_headers["anthropic-beta"] = ",".join(dict.fromkeys(b for b in betas if b))
        if backend.spec.auth == "oauth":
            apply_claude_oauth(payload, getattr(backend, "identity", None) and backend.identity.claude_version)
        url = backend.spec.base_url.rstrip("/") + "/v1/messages"
        if backend.spec.auth == "oauth":
            url += "?beta=true"
    else:
        url = backend.spec.base_url.rstrip("/") + "/responses"
        payload["store"] = False
        if backend.spec.flavor == "codex":
            # The subscription endpoint rejects output caps; native OpenCode also omits them.
            payload.pop("max_output_tokens", None)
            payload["stream"] = True
            sid = (headers or {}).get("x-session-id")
            if sid:
                payload["prompt_cache_key"] = sid
            include = list(payload.get("include") or [])
            if "reasoning.encrypted_content" not in include:
                include.append("reasoning.encrypted_content")
            payload["include"] = include
    stream = bool(payload.get("stream"))
    request = backend.client.build_request("POST", url, json=payload, headers=request_headers)
    response = await backend.client.send(request, stream=True)
    result = BackendResult(
        status=response.status_code,
        headers=response_headers(response.headers, "text/event-stream" if stream else "application/json"),
        upstream_request=payload,
    )
    if not stream or response.status_code >= 400:
        try:
            await response.aread()
            try:
                data = response.json()
            except ValueError:
                result.native = {"raw": response.text}
                result.error = "upstream returned invalid JSON"
                result.status = 502
                result.json_body = {"error": {"type": "upstream_error", "message": result.error}}
                return result
            if not isinstance(data, dict):
                result.native = {"raw": data}
                result.error = "upstream returned a non-object response"
                result.status = 502
                result.json_body = {"error": {"type": "upstream_error", "message": result.error}}
                return result
            result.json_body = data
            capture = NativeCapture()
            capture.absorb_json(data)
            result.native = capture.dump()
            usage = data.get("usage")
            result.usage = anthropic_usage(usage) if anthropic and usage else responses_usage(usage)
            if response.status_code >= 400:
                result.error = _error_message(data)
                result.headers["content-type"] = "application/json"
            else:
                normalized = anthropic_json_to_openai(data, model) if anthropic else responses_json_to_openai(data, model)
                message = normalized["choices"][0]["message"]
                result.output_text = message.get("content") or ""
                result.thinking_text = message.get("reasoning") or ""
                result.tool_calls = message.get("tool_calls") or []
            return result
        finally:
            await response.aclose()

    async def chunks():
        parser = _AnthropicSSE(model) if anthropic else _ResponsesSSE(model)
        def error_event(message):
            if anthropic:
                event = {"type": "error", "error": {"type": "api_error", "message": message}}
            else:
                event = {"type": "error", "code": "upstream_stream_error", "message": message, "param": None}
            return f"event: error\ndata: {json.dumps(event)}\n\n".encode()
        try:
            async for piece in response.aiter_bytes():
                parser.feed(piece)
                yield piece
            parser.finish()
            if parser.error and parser.error.startswith("upstream stream ended"):
                yield error_event(parser.error)
        except httpx.HTTPError as exc:
            parser.error = f"upstream stream transport failure: {type(exc).__name__}"
            yield error_event(parser.error)
        finally:
            result.output_text = parser.output_text
            result.thinking_text = parser.thinking_text
            result.tool_calls = parser.tool_calls
            result.finish_reason = parser.finish_reason
            result.usage = parser.usage
            result.native = parser.capture.dump()
            result.error = parser.error or result.error
            with anyio.CancelScope(shield=True):
                await response.aclose()

    if requested_stream:
        result.stream = chunks()
    else:
        async for _ in chunks():
            pass
        result.headers["content-type"] = "application/json"
        completed = (result.native or {}).get("completed")
        if completed and not result.error:
            result.json_body = deepcopy(completed)
            if not completed.get("output"):
                # Codex can omit output from its terminal summary. Reassemble the
                # completed items for JSON clients; keep the raw capture untouched.
                items = {}
                for event in (result.native or {}).get("events", []):
                    if event.get("type") == "response.output_item.done" and isinstance(event.get("item"), dict):
                        items[event.get("output_index", len(items))] = event["item"]
                if items:
                    result.json_body["output"] = [deepcopy(items[index]) for index in sorted(items)]
        else:
            result.status = 502
            result.json_body = {"error": {"type": "upstream_error", "message": result.error or "missing terminal response"}}
    return result
