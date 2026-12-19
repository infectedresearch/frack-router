import asyncio
from types import SimpleNamespace
import pytest
from frack_router.live_requests import tracked, attach, snapshot
from frack_router.backends.base import BackendResult


@pytest.mark.asyncio
async def test_wait_stream_usage_and_disconnect_cleanup():
    ready, proceed = asyncio.Event(), asyncio.Event()
    key = SimpleNamespace(label="tester", auth_user_id=7)
    result = BackendResult(200)
    class Router:
        @tracked
        async def complete(self, key, body):
            meta = {"rid": "test", "spec": SimpleNamespace(id="selected", backend="provider")}
            attach(meta)
            ready.set()
            await proceed.wait()
            async def stream():
                result.output_text = "hello"
                result.usage = {"prompt_tokens": 10, "completion_tokens": 2}
                yield b"hello"
                await asyncio.Event().wait()
            result.stream = stream()
            return result, meta
    router = Router()
    task = asyncio.create_task(router.complete(key, {"model": "auto", "messages": [{"role": "user", "content": "work"}]}))
    await ready.wait()
    row = snapshot(router)["requests"][0]
    assert (row["model"], row["initiator"], row["phase"]) == ("selected", "tester", "waiting for provider")
    assert row["completion_tokens"] is None
    proceed.set()
    response, _ = await task
    assert await anext(response.stream) == b"hello"
    row = snapshot(router)["requests"][0]
    assert (row["completion_tokens"], row["output_chars"], row["activity"]) == (2, 5, "work")
    assert row["response_bytes"] == 5
    await response.stream.aclose()
    assert snapshot(router)["count"] == 0


@pytest.mark.asyncio
async def test_failure_and_cancel_cleanup():
    key = SimpleNamespace(label="tester", auth_user_id=None)
    class Router:
        @tracked
        async def complete(self, key, body):
            raise asyncio.CancelledError()
    router = Router()
    with pytest.raises(asyncio.CancelledError):
        await router.complete(key, {"model": "m"})
    assert snapshot(router)["count"] == 0
