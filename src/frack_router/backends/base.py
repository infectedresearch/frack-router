from __future__ import annotations

from collections.abc import AsyncIterator
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..config import BackendSpec

_SAFE_RESPONSE_HEADERS = frozenset(
    {
        "retry-after",
        "retry-after-ms",
        "request-id",
        "x-request-id",
        "openai-request-id",
        "x-should-retry",
    }
)
_SAFE_RESPONSE_HEADER_PREFIXES = (
    "ratelimit-",
    "x-ratelimit-",
    "anthropic-ratelimit-",
    "openai-ratelimit-",
    # ChatGPT/Codex pushes subscription headroom here; without it we are blind
    # to the OpenAI plan windows.
    "x-codex-",
)


def response_headers(headers: Any, content_type: str) -> dict[str, str]:
    """Forward retry/quota diagnostics without leaking arbitrary provider headers."""
    out = {"content-type": content_type}
    for name, value in headers.items():
        lower = str(name).lower()
        if lower in _SAFE_RESPONSE_HEADERS or lower.startswith(_SAFE_RESPONSE_HEADER_PREFIXES):
            out[lower] = str(value)[:2000]
    return out


class NativeCapture:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.encrypted: list[str] = []
        self.signatures: list[str] = []
        self.completed: dict[str, Any] | None = None

    def add_event(self, event: dict[str, Any] | None) -> None:
        if not event:
            return
        self._extract(event)
        self.events.append(event)

    def absorb_json(self, data: dict[str, Any] | None) -> None:
        if not data:
            return
        self.completed = data
        self._extract(data)

    def dump(self) -> dict[str, Any] | None:
        out: dict[str, Any] = {}
        if self.events:
            out["events"] = self.events
        if self.encrypted:
            out["encrypted_reasoning"] = self.encrypted
        if self.signatures:
            out["signatures"] = self.signatures
        if self.completed is not None:
            out["completed"] = self.completed
        return out or None

    def _extract(self, event: dict[str, Any]) -> None:
        self._take_secret(event)
        item = event.get("item")
        if isinstance(item, dict):
            self._take_secret(item)
        for item in event.get("output") or []:
            if isinstance(item, dict):
                self._take_secret(item)
        resp = event.get("response")
        if isinstance(resp, dict):
            if event.get("type") in ("response.completed", "response.incomplete") or self.completed is None:
                if event.get("type") in ("response.completed", "response.incomplete"):
                    self.completed = resp
            for item in resp.get("output") or []:
                if isinstance(item, dict):
                    self._take_secret(item)
        for block in event.get("content") or []:
            if isinstance(block, dict):
                self._take_secret(block)
        block = event.get("content_block")
        if isinstance(block, dict):
            self._take_secret(block)
        delta = event.get("delta")
        if isinstance(delta, dict) and delta.get("type") == "signature_delta" and delta.get("signature"):
            self._add_sig(str(delta["signature"]))

    def _take_secret(self, obj: dict[str, Any]) -> None:
        enc = obj.get("encrypted_content")
        if isinstance(enc, str) and enc:
            if enc not in self.encrypted:
                self.encrypted.append(enc)
        sig = obj.get("signature")
        if isinstance(sig, str) and sig:
            self._add_sig(sig)

    def _add_sig(self, sig: str) -> None:
        if sig not in self.signatures:
            self.signatures.append(sig)


@dataclass
class BackendResult:
    status: int
    headers: dict[str, str] = field(default_factory=dict)
    json_body: dict[str, Any] | None = None
    stream: AsyncIterator[bytes] | None = None
    output_text: str = ""
    thinking_text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    error: str | None = None
    upstream_request: dict[str, Any] | None = None
    native: dict[str, Any] | None = None

    def persisted_response(self) -> dict[str, Any] | None:
        body = deepcopy(self.json_body)
        if body is None:
            content = self.output_text or (None if self.tool_calls else "")
            message: dict[str, Any] = {"role": "assistant", "content": content}
            if self.thinking_text:
                message["reasoning"] = self.thinking_text
            if self.tool_calls:
                message["tool_calls"] = self.tool_calls
            finish = self.finish_reason or ("tool_calls" if self.tool_calls else "stop")
            return {
                "id": "chatcmpl-stream",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": self.usage,
            }
        if self.thinking_text:
            try:
                msg = body["choices"][0]["message"]
                if isinstance(msg, dict) and not msg.get("reasoning"):
                    msg["reasoning"] = self.thinking_text
            except (KeyError, IndexError, TypeError):
                pass
        return body


class Backend(Protocol):
    spec: BackendSpec

    async def complete(
        self,
        upstream_id: str,
        body: dict[str, Any],
        *,
        stream: bool,
        client_headers: dict[str, str] | None = None,
    ) -> BackendResult: ...
