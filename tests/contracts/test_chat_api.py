from __future__ import annotations

import json
from pathlib import Path
import threading
import time

from fastapi.testclient import TestClient
from openai import OpenAI
import pytest

from layerferry.serving.api import create_app


def test_monitor_endpoints_share_stable_service_identity(client):
    import uuid

    identities = [client.get(path).json()["instance_id"] for path in (
        "/api/status", "/api/metrics", "/api/requests", "/api/about",
    )]
    assert len(set(identities)) == 1
    assert uuid.UUID(identities[0]).hex == identities[0]
    assert client.post("/v1/chat/completions", json=body()).status_code == 200
    assert client.get("/api/requests").json()["instance_id"] == identities[0]


def test_new_service_has_new_identity_even_when_sequence_restarts():
    identities = []
    for _ in range(2):
        with TestClient(create_app(StubEngine(), {"sampling": {"max_tokens": 8}})) as client:
            assert client.post("/v1/chat/completions", json=body()).status_code == 200
            page = client.get("/api/requests").json()
            assert page["data"][0]["sequence"] == 1
            identities.append(page["instance_id"])
    assert identities[0] != identities[1]


class StubEngine:
    model_id = "test-model"
    ready = True

    def __init__(self):
        self.calls = []
        self.fail = False
        self.missing_end = False
        self.cancel_seen = threading.Event()

    def count_tokens(self, messages):
        return sum(len(message["content"]) for message in messages) + 5

    def validate_request(self, messages, options):
        if messages[0]["content"] == "bad template":
            raise ValueError("Invalid chat template")

    def generate(self, messages, options, cancel, request_id, source="api"):
        self.calls.append((threading.current_thread().name, options, source))
        try:
            yield {"type": "token", "content": "你"}
            if self.fail:
                raise RuntimeError("a prompt must not be retained")
            yield {"type": "token", "content": "好\n💡"}
            if not self.missing_end:
                yield {"type": "end", "prompt_tokens": 9, "completion_tokens": 2,
                       "finish_reason": "length", "cache": {
                           "prefill_hits": 2, "prefill_misses": 2,
                           "decode_hits": 3, "decode_misses": 1, "h2d_bytes": 100,
                       }, "timings": {"prefill_tokens_per_second": 25.0, "decode_tokens_per_second": 12.0}}
        finally:
            if cancel.is_set():
                self.cancel_seen.set()

    def status(self):
        return {"state": "Idle", "ready": self.ready}

    def metrics(self):
        return {"cache": {"prefill_hits": 0, "prefill_misses": 0,
                          "decode_hits": 3, "decode_misses": 1},
                "context": {"max_context": 64}}

    def about(self):
        return {"version": "test", "model": {"id": self.model_id, "max_context": 64, "vocab_size": 100}}


@pytest.fixture
def engine():
    return StubEngine()


@pytest.fixture
def client(engine):
    app = create_app(engine, {"sampling": {"max_tokens": 8}})
    with TestClient(app) as client:
        yield client


def body(**updates):
    return {"model": "test-model", "messages": [{"role": "user", "content": "hello"}], **updates}


def events(response):
    # Parse every byte boundary, including inside multibyte UTF-8 and the SSE delimiter.
    import codecs
    decoder = codecs.getincrementaldecoder("utf-8")()
    buffer, output = "", []
    for byte in response.content:
        buffer += decoder.decode(bytes([byte]))
        while "\n\n" in buffer:
            packet, buffer = buffer.split("\n\n", 1)
            data = packet.removeprefix("data: ")
            output.append(data if data == "[DONE]" else json.loads(data))
    assert not buffer
    return output


def test_nonstream_and_actual_engine_usage(client, engine):
    response = client.post("/v1/chat/completions", json=body(max_completion_tokens=7),
                           headers={"X-LayerFerry-Source": "web"})
    assert response.status_code == 200
    data = response.json()
    assert data["object"] == "chat.completion"
    assert data["choices"] == [{"index": 0, "message": {"role": "assistant", "content": "你好\n💡"},
                               "finish_reason": "length"}]
    assert data["usage"] == {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}
    assert response.headers["x-request-id"] == data["id"]
    assert abs(data["created"] - time.time()) < 3
    assert engine.calls[0][0] == "layerferry-inference"
    assert engine.calls[0][1]["max_tokens"] == 7
    assert engine.calls[0][2] == "web"


def test_sse_standard_chunks_and_usage(client):
    response = client.post("/v1/chat/completions", json=body(stream=True, stream_options={"include_usage": True}))
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    chunks = events(response)
    assert chunks[-1] == "[DONE]"
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert "".join(item["choices"][0]["delta"].get("content", "") for item in chunks[:-2]) == "你好\n💡"
    assert chunks[-3]["choices"][0]["finish_reason"] == "length"
    assert chunks[-2]["choices"] == []
    assert chunks[-2]["usage"]["total_tokens"] == 11
    assert len({(item["id"], item["created"], item["model"]) for item in chunks[:-1]}) == 1


def test_sdk_models_nonstream_and_stream(client):
    sdk = OpenAI(api_key="local", base_url="http://testserver/v1", http_client=client)
    assert sdk.models.list().data[0].id == "test-model"
    assert sdk.models.retrieve("test-model").owned_by == "local"
    result = sdk.chat.completions.create(model="test-model", messages=[{"role": "user", "content": "hello"}])
    assert result.choices[0].message.content == "你好\n💡"
    chunks = list(sdk.chat.completions.create(model="test-model", messages=[{"role": "user", "content": "hello"}],
                                            stream=True, stream_options={"include_usage": True}))
    assert chunks[-1].usage.total_tokens == 11
    assert chunks[-1].choices == []


@pytest.mark.parametrize("updates,param", [
    ({"temperature": -1}, "temperature"), ({"temperature": True}, "temperature"),
    ({"top_p": 0}, "top_p"), ({"top_k": 101}, "top_k"),
    ({"top_k": 1.5}, "top_k"), ({"max_tokens": 0}, "max_tokens"),
    ({"max_tokens": 2, "max_completion_tokens": 2}, "max_completion_tokens"),
    ({"seed": True}, "seed"), ({"n": 2}, "n"),
    ({"stream": False, "stream_options": {"include_usage": True}}, "stream_options"),
    ({"stream": "true"}, "stream"), ({"stop": [""]}, "stop"),
    ({"tools": [{"type": "function"}]}, "tools"), ({"tool_choice": "auto"}, "tool_choice"),
    ({"reasoning_effort": "high"}, "reasoning_effort"), ({"frequency_penalty": 1}, "frequency_penalty"),
    ({"presence_penalty": 0.1}, "presence_penalty"), ({"repetition_penalty": 1.1}, "repetition_penalty"),
    ({"response_format": {"type": "json_object"}}, "response_format"),
    ({"logprobs": True}, "logprobs"), ({"unknown": 1}, "unknown"),
])
def test_validation_before_stream_headers(client, engine, updates, param):
    response = client.post("/v1/chat/completions", json=body(stream=True, **{k: v for k, v in updates.items() if k != "stream"})
                           if "stream" not in updates else body(**updates))
    assert response.status_code == 400
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["error"]["param"] == param
    assert not engine.calls


@pytest.mark.parametrize("messages", [[], [{"role": "user", "content": [{"type": "image_url"}]}],
    [{"role": "assistant", "content": "hello"}],
    [{"role": "user", "content": "a"}, {"role": "system", "content": "b"}],
    [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}],
])
def test_message_validation(client, messages):
    assert client.post("/v1/chat/completions", json=body(messages=messages, stream=True)).status_code == 400


def test_bad_json_unknown_model_context_and_not_ready(client, engine):
    assert client.post("/v1/chat/completions", content="{").status_code == 400
    assert client.post("/v1/chat/completions", json=body(model="missing")).status_code == 404
    assert client.get("/v1/models/missing").status_code == 404
    budget = client.post("/v1/chat/completions", json=body(stream=True, max_tokens=55))
    assert budget.status_code == 400
    assert budget.json()["error"]["code"] == "context_length_exceeded"
    invalid = client.post("/v1/chat/completions", json=body(messages=[{"role": "user", "content": "bad template"}], stream=True))
    assert invalid.status_code == 400
    engine.ready = False
    assert client.post("/v1/chat/completions", json=body()).status_code == 503
    assert client.get("/health").status_code == 503
    assert client.get("/api/about").status_code == 200
    assert not engine.calls


def test_engine_error_nonstream_and_midstream(client, engine):
    engine.fail = True
    response = client.post("/v1/chat/completions", json=body())
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "generation_failed"
    response = client.post("/v1/chat/completions", json=body(stream=True))
    chunks = events(response)
    assert chunks[-1]["error"]["code"] == "generation_failed"
    assert "[DONE]" not in chunks
    assert not any(item.get("usage") for item in chunks)
    history = client.get("/api/requests").json()["data"]
    assert history[0]["status"] == "error"
    assert "a prompt must not be retained" not in json.dumps(history)


def test_missing_end_is_error_not_fake_usage(client, engine):
    engine.missing_end = True
    response = client.post("/v1/chat/completions", json=body(stream=True))
    chunks = events(response)
    assert chunks[-1]["error"]["code"] == "generation_failed"
    assert "[DONE]" not in chunks


def test_monitor_contract_no_prompt_retention_and_cache_denominators(client):
    client.post("/v1/chat/completions", json=body())
    status = client.get("/api/status").json()
    assert status["ready"] and status["queue_length"] == 0
    metrics = client.get("/api/metrics").json()
    assert metrics["engine"]["cache"]["prefill_hit_rate"] is None
    assert metrics["engine"]["cache"]["decode_hit_rate"] == 0.75
    assert metrics["engine"]["cache"]["decode_requests"] == 4
    assert "memory_total_bytes" in metrics["hardware"]["gpu"]
    requests = client.get("/api/requests").json()["data"]
    assert requests[0]["status"] == "completed" and requests[0]["reused_tokens"] == 0
    assert requests[0]["cache"]["decode_hit_rate"] == 0.75
    assert requests[0]["cache"]["decode_requests"] == 4
    assert requests[0]["cache"]["transfer_seconds"] is None
    assert requests[0]["prefill_tokens_per_second"] == 25.0
    assert "hello" not in json.dumps(requests)
    assert client.get("/api/requests?limit=101").status_code == 400
    assert client.get("/api/requests?limit=invalid").status_code == 400
    about = client.get("/api/about").json()
    assert about["base_url"] == "http://testserver/v1"
    assert about["capabilities"]["vision"] is False
    assert about["sampling_defaults"]["max_tokens"] == 8


def test_frontend_fallback_does_not_replace_api_errors(engine, tmp_path: Path):
    (tmp_path / "index.html").write_text("<html>LayerFerry</html>", encoding="utf-8")
    (tmp_path / "app.js").write_text("console.log('app')", encoding="utf-8")
    app = create_app(engine, {"serving": {"web_dist": str(tmp_path)}})
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/monitor").text == "<html>LayerFerry</html>"
        assert client.get("/app.js").status_code == 200
        for path in ("/api/missing", "/v1/missing", "/missing.js"):
            response = client.get(path)
            assert response.status_code == 404
            assert "error" in response.json()


def test_queue_full_has_429_envelope_before_stream_headers():
    class Waiting(StubEngine):
        def __init__(self):
            super().__init__()
            self.started = threading.Event()
            self.release = threading.Event()

        def generate(self, messages, options, cancel, request_id, source="api"):
            self.started.set()
            while not self.release.wait(0.01):
                if cancel.is_set():
                    raise InterruptedError()
            yield {"type": "end", "prompt_tokens": 1, "completion_tokens": 0, "finish_reason": "stop"}

    engine = Waiting()
    app = create_app(engine, {"serving": {"queue_depth": 1}, "sampling": {"max_tokens": 8}})
    with TestClient(app) as client:
        active = client.portal.call(app.state.worker.submit, "active", [], {}, "api", 1)
        assert engine.started.wait(2)
        waiting = client.portal.call(app.state.worker.submit, "waiting", [], {}, "web", 1)
        response = client.post("/v1/chat/completions", json=body(stream=True))
        assert response.status_code == 429
        assert response.headers["content-type"].startswith("application/json")
        assert response.json()["error"]["code"] == "queue_full"
        status = client.get("/api/status").json()
        assert status["request_id"] == "active" and status["queue_length"] == 1
        app.state.worker.cancel(waiting)
        app.state.worker.cancel(active)


def test_real_http_sse_abort_cancels_engine_and_next_request_is_clean():
    import httpx
    import socket
    import uvicorn

    class Slow(StubEngine):
        def __init__(self):
            super().__init__()
            self.cleaned = threading.Event()
            self.counter = 0

        def generate(self, messages, options, cancel, request_id, source="api"):
            self.counter += 1
            first = self.counter == 1
            try:
                yield {"type": "token", "content": "你"}
                if first:
                    while not cancel.wait(0.01):
                        yield {"type": "token", "content": "好"}
                    raise InterruptedError()
                yield {"type": "end", "prompt_tokens": 9, "completion_tokens": 1, "finish_reason": "stop"}
            finally:
                if first and cancel.is_set():
                    time.sleep(0.03)
                    self.cleaned.set()

    engine = Slow()
    app = create_app(engine, {"sampling": {"max_tokens": 8}})
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(8)
    host, port = listener.getsockname()
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="on"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 5
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.01)
        assert server.started
        with httpx.Client(base_url=f"http://{host}:{port}", timeout=5) as client:
            with client.stream("POST", "/v1/chat/completions", json=body(stream=True)) as response:
                assert response.status_code == 200
                request_id = response.headers["x-request-id"]
                for line in response.iter_lines():
                    if '"content"' in line:
                        break
            assert engine.cleaned.wait(3)
            next_response = client.post("/v1/chat/completions", json=body())
            assert next_response.status_code == 200
            assert next_response.json()["choices"][0]["message"]["content"] == "你"
            summaries = client.get("/api/requests").json()["data"]
            first = next(row for row in summaries if row["id"] == request_id)
            assert first["status"] == "cancelled" and first["completion_tokens"] is None
            assert summaries[0]["status"] == "completed"
    finally:
        server.should_exit = True
        thread.join(5)
        listener.close()
        assert not thread.is_alive()


@pytest.mark.parametrize("stream", [False, True])
def test_typed_runtime_context_error_has_consistent_code(client, engine, stream):
    from layerferry.runtime.context import ContextLengthExceeded

    def validate(messages, options):
        raise ContextLengthExceeded(57, options["max_tokens"], 64)

    engine.validate_request = validate
    response = client.post("/v1/chat/completions", json=body(max_tokens=8, stream=stream))
    assert response.status_code == 400
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["error"]["code"] == "context_length_exceeded"
    assert response.json()["error"]["param"] == "max_tokens"
    assert not engine.calls
    assert client.get("/api/requests").json()["data"] == []


def test_token_budget_counts_template_and_output_without_queue_or_generation(client, engine):
    response = client.post("/api/token-budget", json=body(max_tokens=54))
    assert response.status_code == 200
    assert response.json() == {"model": "test-model", "tokenizer": "model_chat_template",
        "prompt_tokens": 10, "max_tokens": 54, "max_context": 64, "total_tokens": 64,
        "remaining_tokens": 0, "excess_tokens": 0, "fits": True}
    overflow = client.post("/api/token-budget", json=body(max_tokens=55)).json()
    assert not overflow["fits"] and overflow["excess_tokens"] == 1
    assert not engine.calls
    assert client.get("/api/requests").json()["data"] == []


def test_token_budget_validates_bad_model_roles_parameters_and_readiness(client, engine):
    assert client.post("/api/token-budget", content="{").status_code == 400
    assert client.post("/api/token-budget", json=body(model="missing")).status_code == 404
    assert client.post("/api/token-budget", json=body(max_tokens=0)).status_code == 400
    assert client.post("/api/token-budget", json=body(seed=2 ** 64)).status_code == 400
    assert client.post("/api/token-budget", json=body(messages=[{"role": "assistant", "content": "a"}])).status_code == 400
    engine.ready = False
    response = client.post("/api/token-budget", json=body())
    assert response.status_code == 503 and response.json()["error"]["code"] == "model_not_ready"
    assert not engine.calls
