import asyncio
import threading
import time

from unittest import TestCase

from layerferry.serving.worker import InferenceWorker, QueueFull


class BlockingEngine:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.cleaned = threading.Event()
        self.seen = []
        self.active = 0
        self.max_active = 0

    def generate(self, messages, options, cancel, request_id, source="api"):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.seen.append(request_id)
        self.started.set()
        try:
            while not self.release.wait(0.01):
                if cancel.is_set():
                    # Model work already submitted needs to finish safely before a successor.
                    time.sleep(0.03)
                    raise InterruptedError()
            yield {"type": "token", "content": request_id}
            yield {"type": "end", "prompt_tokens": 1, "completion_tokens": 1, "finish_reason": "stop"}
        finally:
            self.active -= 1
            self.cleaned.set()


async def drained(job):
    result = []
    while True:
        event = await asyncio.wait_for(job.events.get(), 3)
        if event["type"] == "_complete":
            return result
        result.append(event)


def test_bound_queue_queued_cancel_and_safe_active_cancel():
    async def scenario():
        engine = BlockingEngine()
        worker = InferenceWorker(engine, queue_depth=2)
        first = worker.submit("first", [], {}, "api", 1)
        assert await asyncio.to_thread(engine.started.wait, 2)
        queued = worker.submit("queued", [], {}, "api", 1)
        next_job = worker.submit("next", [], {}, "web", 1)
        with TestCase().assertRaises(QueueFull):
            worker.submit("overflow", [], {}, "api", 1)
        worker.cancel(queued)
        assert (await drained(queued)) == []
        replacement = worker.submit("replacement", [], {}, "api", 1)
        assert worker.status()["queue_length"] == 2
        worker.cancel(first)
        assert await drained(first) == []
        assert engine.cleaned.is_set()
        engine.release.set()
        assert (await drained(next_job))[-1]["finish_reason"] == "stop"
        assert (await drained(replacement))[-1]["completion_tokens"] == 1
        assert engine.seen == ["first", "next", "replacement"]
        assert engine.max_active == 1
        summaries = {row["id"]: row for row in worker.recent()["data"]}
        assert summaries["first"]["status"] == "cancelled"
        assert summaries["queued"]["status"] == "cancelled"
        assert summaries["next"]["source"] == "web"
        await asyncio.to_thread(worker.close)
    asyncio.run(scenario())


def test_backpressure_preserves_all_tokens_and_terminal_event():
    class ManyTokens:
        def generate(self, messages, options, cancel, request_id, source="api"):
            for number in range(400):
                yield {"type": "token", "content": str(number)}
            yield {"type": "end", "prompt_tokens": 2, "completion_tokens": 400, "finish_reason": "length"}

    async def scenario():
        worker = InferenceWorker(ManyTokens())
        job = worker.submit("many", [], {}, "api", 1)
        await asyncio.sleep(0.05)
        assert job.events.qsize() <= 128
        result = await drained(job)
        assert [event["content"] for event in result[:-1]] == [str(n) for n in range(400)]
        assert result[-1]["completion_tokens"] == 400
        await asyncio.to_thread(worker.close)
    asyncio.run(scenario())


def test_history_bound_cursor_and_shutdown_cancellation():
    async def scenario():
        engine = BlockingEngine()
        worker = InferenceWorker(engine, history_size=3)
        engine.release.set()
        for index in range(5):
            await drained(worker.submit(str(index), [], {}, "api", 1))
        page = worker.recent(2)
        assert [row["sequence"] for row in page["data"]] == [5, 4]
        assert page["next_cursor"] == 4
        assert [row["sequence"] for row in worker.recent(2, 4)["data"]] == [3]
        engine.release.clear()
        engine.started.clear()
        active = worker.submit("active", [], {}, "api", 1)
        assert await asyncio.to_thread(engine.started.wait, 2)
        waiting = worker.submit("waiting", [], {}, "api", 1)
        await asyncio.to_thread(worker.close)
        assert active.summary["status"] == waiting.summary["status"] == "cancelled"
        assert engine.active == 0
    asyncio.run(scenario())


def test_cancel_stalled_consumer_unblocks_worker():
    class Forever:
        def __init__(self):
            self.closed = threading.Event()

        def generate(self, messages, options, cancel, request_id, source="api"):
            try:
                while not cancel.is_set():
                    yield {"type": "token", "content": "x"}
            finally:
                self.closed.set()

    async def scenario():
        engine = Forever()
        worker = InferenceWorker(engine)
        job = worker.submit("stalled", [], {}, "api", 1)
        while job.events.qsize() < 128:
            await asyncio.sleep(0.005)
        worker.cancel(job)
        assert await asyncio.to_thread(engine.closed.wait, 2)
        await asyncio.to_thread(worker.close)
        assert job.summary["status"] == "cancelled"
    asyncio.run(scenario())
