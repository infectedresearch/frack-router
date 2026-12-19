"""Process-local request lifetimes; never retains completed prompts or credentials."""
from contextvars import ContextVar
from functools import wraps
import time
import uuid

_current = ContextVar("live_request", default=None)


def attach(meta):
    row = _current.get()
    if row is not None:
        row["meta"] = meta


def snapshot(router):
    rows = []
    for row in getattr(router, "live_requests", {}).values():
        meta = row.get("meta", {})
        spec = meta.get("spec")
        result = row.get("result")
        usage = (result.usage or {}) if result else {}
        rows.append({
            "id": meta.get("rid", row["id"]),
            "initiator": row["initiator"], "account_id": row["account_id"],
            "requested_model": row["requested_model"],
            "model": spec.id if spec else None,
            "backend": spec.backend if spec else None,
            "elapsed_s": round(time.monotonic() - row["started"], 1),
            "phase": "streaming" if result else ("waiting for provider" if spec else "routing"),
            "activity": row["activity"],
            "prompt_tokens": usage.get("prompt_tokens", usage.get("input_tokens")),
            "completion_tokens": usage.get("completion_tokens", usage.get("output_tokens")),
            "output_chars": len(result.output_text) if result else 0,
            "response_bytes": row.get("response_bytes", 0),
            "tools": [str(t.get("function", {}).get("name") or t.get("name") or "tool")[:100]
                      for t in (result.tool_calls if result else [])][-5:],
        })
    return {"requests": rows, "count": len(rows), "updated_at": time.time()}


def tracked(fn):
    @wraps(fn)
    async def wrapped(self, key, body, **kwargs):
        if not hasattr(self, "live_requests"):
            self.live_requests = {}
        rid = uuid.uuid4().hex
        messages = body.get("messages") or body.get("input") or []
        activity = ""
        if isinstance(messages, str):
            activity = messages
        elif isinstance(messages, list):
            for message in reversed(messages):
                if isinstance(message, dict) and message.get("role") == "user":
                    content = message.get("content", "")
                    if isinstance(content, str):
                        activity = content
                    elif isinstance(content, list):
                        activity = " ".join(str(c.get("text", "")) for c in content if isinstance(c, dict))
                    break
        row = {"id": rid, "started": time.monotonic(), "initiator": key.label,
               "account_id": key.auth_user_id, "requested_model": str(body.get("model", "")),
               "activity": " ".join(activity.split())[:180]}
        self.live_requests[rid] = row
        token = _current.set(row)
        streaming = False
        try:
            result, meta = await fn(self, key, body, **kwargs)
            row.update(result=result, meta=meta)
            if result.stream is not None:
                original = result.stream
                async def stream():
                    try:
                        async for chunk in original:
                            row["response_bytes"] = row.get("response_bytes", 0) + len(chunk)
                            yield chunk
                    finally:
                        self.live_requests.pop(rid, None)
                        await original.aclose()
                result.stream = stream()
                streaming = True
            return result, meta
        finally:
            _current.reset(token)
            if not streaming:
                self.live_requests.pop(rid, None)
    return wrapped
