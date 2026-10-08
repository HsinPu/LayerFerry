"""OpenAI text Chat Completions subset and LayerFerry monitor endpoints."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import copy
import json
import math
from pathlib import Path
import time
from typing import Any
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.exceptions import HTTPException
from starlette.concurrency import run_in_threadpool

from layerferry import __version__
from layerferry.observability.metrics import HardwareSampler
from layerferry.runtime.context import ContextLengthExceeded, token_budget
from .protocol import Engine
from .worker import InferenceWorker, Job, QueueFull, WorkerClosed


class APIError(Exception):
    def __init__(self, message: str, status: int = 400, param: str | None = None,
                 code: str | None = None, request_id: str | None = None):
        self.message, self.status, self.param, self.code = message, status, param, code
        self.request_id = request_id


def error_body(message: str, status: int, param: str | None = None,
               code: str | None = None) -> dict:
    return {"error": {"message": message,
                      "type": "server_error" if status >= 500 else "invalid_request_error",
                      "param": param, "code": code}}


def setting(config: Any, *path: str, default: Any = None) -> Any:
    value = config
    for part in path:
        value = value.get(part) if isinstance(value, dict) else getattr(value, part, None)
        if value is None:
            return default
    return value


def _number(value: Any, param: str, lower: float, upper: float | None = None,
            *, integer: bool = False, exclusive_lower: bool = False) -> int | float:
    if (type(value) is not int if integer else
            (not isinstance(value, (int, float)) or isinstance(value, bool))):
        raise APIError(f"{param} must be {'an integer' if integer else 'a number'}", param=param)
    if (not isinstance(value, int) and not math.isfinite(value)) or (value <= lower if exclusive_lower else value < lower):
        raise APIError(f"{param} is out of range", param=param)
    if upper is not None and value > upper:
        raise APIError(f"{param} must not exceed {upper}", param=param)
    return value


def _defaults(engine: Engine, config: Any) -> dict:
    about = engine.about()
    reported = about.get("sampling_defaults", about.get("sampling", {})) or {}
    defaults = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 256}
    for key in defaults:
        if key in reported:
            defaults[key] = reported[key]
        defaults[key] = setting(config, "sampling", key, default=defaults[key])
    seed = setting(config, "sampling", "seed", default=reported.get("seed"))
    if seed is not None:
        defaults["seed"] = seed
    return defaults


def validate_body(body: Any, engine: Engine, config: Any) -> tuple[list[dict], dict, bool, bool]:
    if not isinstance(body, dict):
        raise APIError("Request body must be a JSON object")
    allowed = {"model", "messages", "temperature", "top_p", "top_k", "max_tokens",
               "max_completion_tokens", "stream", "stream_options", "stop", "seed", "n",
               "frequency_penalty", "presence_penalty", "tools", "tool_choice",
               "reasoning_effort", "reasoning", "response_format", "logprobs",
               "top_logprobs", "repetition_penalty"}
    unknown = sorted(body.keys() - allowed)
    if unknown:
        raise APIError(f"Unsupported parameter: {unknown[0]}", param=unknown[0], code="unsupported_parameter")
    if not isinstance(body.get("model"), str) or not body["model"]:
        raise APIError("model is required", param="model")
    if body["model"] != engine.model_id:
        raise APIError("Unknown model", 404, "model", "model_not_found")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise APIError("messages must be a nonempty array", param="messages")
    normalized = []
    previous = None
    for index, message in enumerate(messages):
        param = f"messages[{index}]"
        if not isinstance(message, dict) or set(message) - {"role", "content"}:
            raise APIError("Only text role/content messages are supported", param=param)
        role = message.get("role")
        if role not in ("system", "user", "assistant"):
            raise APIError("Supported roles are system, user, assistant", param=f"{param}.role")
        if not isinstance(message.get("content"), str):
            raise APIError("Only text message content is supported", param=f"{param}.content", code="unsupported_content")
        if (role == "system" and index != 0) or (role == "assistant" and previous != "user"):
            raise APIError("Invalid chat role order", param=f"{param}.role")
        if role == "user" and previous == "user":
            raise APIError("User and assistant messages must alternate", param=f"{param}.role")
        normalized.append({"role": role, "content": message["content"]})
        previous = role
    if previous != "user":
        raise APIError("The final message must have user role", param="messages")
    for key in ("tools", "tool_choice", "reasoning_effort", "reasoning", "response_format",
                "logprobs", "top_logprobs"):
        neutral = key not in body or body[key] is None
        neutral = neutral or (key == "tools" and body[key] == [] and isinstance(body[key], list))
        neutral = neutral or (key == "logprobs" and body[key] is False)
        if not neutral:
            raise APIError(f"{key} is not supported", param=key, code="unsupported_parameter")
    for key in ("frequency_penalty", "presence_penalty"):
        if key in body:
            _number(body[key], key, -2, 2)
            if body[key] != 0:
                raise APIError(f"{key} is not supported", param=key, code="unsupported_parameter")
    if "repetition_penalty" in body:
        _number(body["repetition_penalty"], "repetition_penalty", 0, exclusive_lower=True)
        if body["repetition_penalty"] != 1:
            raise APIError("repetition_penalty is not supported", param="repetition_penalty", code="unsupported_parameter")
    if type(body.get("n", 1)) is not int or body.get("n", 1) != 1:
        raise APIError("Only n=1 is supported", param="n", code="unsupported_parameter")
    if "max_tokens" in body and "max_completion_tokens" in body:
        raise APIError("Specify only one output token limit", param="max_completion_tokens")
    options = _defaults(engine, config)
    for key in ("temperature", "top_p", "top_k", "seed"):
        if key in body:
            options[key] = body[key]
    options["max_tokens"] = body.get("max_tokens", body.get("max_completion_tokens", options["max_tokens"]))
    _number(options["temperature"], "temperature", 0, 2)
    _number(options["top_p"], "top_p", 0, 1, exclusive_lower=True)
    vocab_size = engine.about().get("model", {}).get("vocab_size")
    _number(options["top_k"], "top_k", 0, vocab_size, integer=True)
    _number(options["max_tokens"], "max_tokens", 0, integer=True, exclusive_lower=True)
    if "seed" in options and (type(options["seed"]) is not int or not -(2 ** 63) <= options["seed"] < 2 ** 64):
        raise APIError("seed must be a supported 64-bit integer", param="seed")
    stop = body.get("stop")
    if isinstance(stop, str):
        stop = [stop]
    if stop is not None:
        if (not isinstance(stop, list) or len(stop) > 4 or
                any(not isinstance(item, str) or not item for item in stop)):
            raise APIError("stop must contain up to four nonempty strings", param="stop")
        options["stop"] = list(stop)
    stream = body.get("stream", False)
    if type(stream) is not bool:
        raise APIError("stream must be a boolean", param="stream")
    stream_options = body.get("stream_options")
    include_usage = False
    if stream_options is not None:
        if not stream or not isinstance(stream_options, dict) or set(stream_options) - {"include_usage"}:
            raise APIError("stream_options requires stream=true and only supports include_usage", param="stream_options")
        include_usage = stream_options.get("include_usage", False)
        if type(include_usage) is not bool:
            raise APIError("include_usage must be a boolean", param="stream_options.include_usage")
    return normalized, options, stream, include_usage


def _usage(end: dict) -> dict:
    return {"prompt_tokens": end["prompt_tokens"],
            "completion_tokens": end["completion_tokens"],
            "total_tokens": end["prompt_tokens"] + end["completion_tokens"]}


def _sse(payload: dict | str) -> str:
    data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return f"data: {data}\n\n"


async def _events(job: Job, request: Request):
    while True:
        try:
            event = await asyncio.wait_for(job.events.get(), timeout=0.1)
        except TimeoutError:
            if await request.is_disconnected():
                return
            continue
        if event["type"] == "_complete":
            return
        yield event


def create_app(engine: Engine, config: Any = None) -> FastAPI:
    """Create an injectable service; run Uvicorn with exactly one process."""
    instance_id = uuid.uuid4().hex
    worker = InferenceWorker(
        engine,
        int(setting(config, "serving", "queue_depth", default=4)),
        min(200, int(setting(config, "serving", "request_history", default=200))),
    )
    device = str(setting(config, "runtime", "device", default="cuda:0"))
    gpu_index = int(device.partition(":")[2] or 0) if device.startswith("cuda") else 0
    sampler = HardwareSampler(gpu_index=gpu_index)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        worker.start()
        sampler.start()
        try:
            yield
        finally:
            await run_in_threadpool(worker.close)
            await run_in_threadpool(sampler.close)

    app = FastAPI(title="LayerFerry", version=__version__, lifespan=lifespan)
    app.state.engine, app.state.worker, app.state.sampler = engine, worker, sampler

    @app.exception_handler(APIError)
    async def api_error(request: Request, exc: APIError):
        return JSONResponse(error_body(exc.message, exc.status, exc.param, exc.code), status_code=exc.status,
                            headers={"x-request-id": exc.request_id} if exc.request_id else None)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        return JSONResponse(error_body("Invalid request parameters", 400), status_code=400)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return JSONResponse(error_body(str(exc.detail), exc.status_code), status_code=exc.status_code,
                            headers=exc.headers)

    @app.exception_handler(Exception)
    async def server_error(request: Request, exc: Exception):
        return JSONResponse(error_body("Internal server error", 500), status_code=500)

    @app.get("/health")
    async def health():
        ready = bool(engine.ready)
        return JSONResponse({"status": "ok" if ready else "not_ready", "alive": True, "ready": ready},
                            status_code=200 if ready else 503)

    model_created = int(time.time())

    def model_record() -> dict:
        return {"id": engine.model_id, "object": "model", "created": model_created, "owned_by": "local"}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [model_record()]}

    @app.get("/v1/models/{model_id:path}")
    async def model(model_id: str):
        if model_id != engine.model_id:
            raise APIError("Unknown model", 404, "model", "model_not_found")
        return model_record()

    @app.post("/api/token-budget")
    async def budget(request: Request):
        try:
            body = await request.json()
        except (ValueError, UnicodeDecodeError):
            raise APIError("Malformed JSON request body") from None
        messages, options, _, _ = validate_body(body, engine, config)
        if not engine.ready:
            raise APIError("Model is not ready", 503, code="model_not_ready")
        count = getattr(engine, "count_tokens", None)
        if not callable(count):
            raise APIError("Token counting is unavailable", 503, code="tokenizer_unavailable")
        max_context = engine.about().get("model", {}).get(
            "max_context", setting(config, "runtime", "max_context", default=None))
        try:
            prompt_tokens = await run_in_threadpool(count, messages)
            result = token_budget(prompt_tokens, options["max_tokens"], max_context)
        except (ValueError, OverflowError) as exc:
            raise APIError(str(exc), 400, "messages", "invalid_prompt") from None
        return {"model": engine.model_id, "tokenizer": "model_chat_template", **result}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        try:
            body = await request.json()
        except (ValueError, UnicodeDecodeError):
            raise APIError("Malformed JSON request body") from None
        messages, options, stream, include_usage = validate_body(body, engine, config)
        if not engine.ready:
            raise APIError("Model is not ready", 503, code="model_not_ready")
        try:
            validate = getattr(engine, "validate_request", None)
            if callable(validate):
                await run_in_threadpool(validate, messages, options)
            max_context = engine.about().get("model", {}).get(
                "max_context", setting(config, "runtime", "max_context", default=None),
            )
            count = getattr(engine, "count_tokens", None)
            if callable(count) and max_context is not None:
                prompt_tokens = await run_in_threadpool(count, messages)
                if prompt_tokens + options["max_tokens"] > max_context:
                    raise APIError("Prompt and output token budget exceeds context limit", 400,
                                   "max_tokens", "context_length_exceeded")
            elif max_context is not None and options["max_tokens"] > max_context:
                raise APIError("Output token budget exceeds context limit", 400,
                               "max_tokens", "context_length_exceeded")
        except ContextLengthExceeded as exc:
            raise APIError(str(exc), 400, "max_tokens", "context_length_exceeded") from None
        except (ValueError, OverflowError) as exc:
            raise APIError(str(exc), 400, "messages", "invalid_prompt") from None
        if await request.is_disconnected():
            raise APIError("Request cancelled", 499, code="request_cancelled")
        request_id, created = f"chatcmpl-{uuid.uuid4().hex}", int(time.time())
        source = "web" if request.headers.get("x-layerferry-source") == "web" else "api"
        try:
            job = worker.submit(request_id, messages, options, source, created)
        except QueueFull:
            raise APIError("Inference queue is full", 429, code="queue_full") from None
        except WorkerClosed:
            raise APIError("Service is shutting down", 503, code="service_unavailable") from None
        common = {"id": request_id, "created": created, "model": engine.model_id}
        headers = {"x-request-id": request_id}
        if stream:
            async def chunks():
                def chunk(delta: dict, finish: str | None = None) -> dict:
                    return {**common, "object": "chat.completion.chunk", "choices": [
                        {"index": 0, "delta": delta, "finish_reason": finish},
                    ]}
                try:
                    yield _sse(chunk({"role": "assistant"}))
                    async for event in _events(job, request):
                        if event["type"] == "token":
                            yield _sse(chunk({"content": event["content"]}))
                        elif event["type"] == "error":
                            yield _sse(error_body(event["message"], 500, code="generation_failed"))
                            return
                        else:
                            yield _sse(chunk({}, event["finish_reason"]))
                            if include_usage:
                                yield _sse({**common, "object": "chat.completion.chunk",
                                            "choices": [], "usage": _usage(event)})
                            yield _sse("[DONE]")
                            return
                finally:
                    worker.cancel(job)
            return StreamingResponse(chunks(), media_type="text/event-stream",
                                     headers={**headers, "cache-control": "no-cache",
                                              "x-accel-buffering": "no"})
        content = []
        try:
            async for event in _events(job, request):
                if event["type"] == "token":
                    content.append(event["content"])
                elif event["type"] == "error":
                    raise APIError(event["message"], 500, code="generation_failed", request_id=request_id)
                else:
                    return JSONResponse({**common, "object": "chat.completion",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(content)},
                                     "finish_reason": event["finish_reason"]}], "usage": _usage(event)}, headers=headers)
            raise APIError("Request cancelled", 499, code="request_cancelled", request_id=request_id)
        finally:
            worker.cancel(job)

    @app.get("/api/status")
    async def status():
        reported = dict(engine.status())
        queue = worker.status()
        state = reported.get("state", "Idle" if engine.ready else "Unloaded")
        if queue["active"] and state in ("Idle", "Queued"):
            state = "Prefill"
        elif queue["queue_length"] and not queue["active"]:
            state = "Queued"
        return {**reported, **{k: v for k, v in queue.items() if k != "active"},
                "state": state, "ready": bool(engine.ready), "instance_id": instance_id}

    @app.get("/api/metrics")
    async def metrics():
        reported = copy.deepcopy(engine.metrics())
        cache = reported.get("cache")
        if isinstance(cache, dict):
            for phase in ("prefill", "decode"):
                hits, misses = cache.get(f"{phase}_hits"), cache.get(f"{phase}_misses")
                denominator = hits + misses if hits is not None and misses is not None else None
                cache[f"{phase}_requests"] = denominator
                cache[f"{phase}_hit_rate"] = hits / denominator if denominator else None
        return {**sampler.snapshot(), "engine": reported, "latest_request": worker.latest(),
                "instance_id": instance_id}

    @app.get("/api/requests")
    async def requests(limit: int = 20, cursor: int | None = None):
        if not 1 <= limit <= 100:
            raise APIError("limit must be between 1 and 100", param="limit")
        if cursor is not None and cursor < 1:
            raise APIError("cursor must be positive", param="cursor")
        return {**worker.recent(limit, cursor), "instance_id": instance_id}

    @app.get("/api/about")
    async def about(request: Request):
        reported = copy.deepcopy(engine.about())
        capabilities = {"chat": True, "streaming": True, "tool_calling": False,
                        "reasoning": False, "vision": False, "responses": False,
                        "mtp": False, "dflash": False}
        return {**reported, "instance_id": instance_id, "hardware": sampler.snapshot()["hardware"],
                "capabilities": capabilities, "sampling_defaults": _defaults(engine, config),
                "base_url": str(request.base_url).rstrip("/") + "/v1"}

    project_root = Path(__file__).resolve().parents[3]
    web_dist = Path(setting(config, "serving", "web_dist", default=project_root / "web" / "dist"))
    if not web_dist.is_absolute():
        web_dist = project_root / web_dist
    web_dist = web_dist.resolve()

    @app.get("/{path:path}")
    async def frontend(path: str):
        if path == "v1" or path.startswith("v1/") or path == "api" or path.startswith("api/") or path.startswith("health"):
            raise APIError("Not found", 404, code="not_found")
        target = (web_dist / path).resolve()
        if target.is_relative_to(web_dist) and target.is_file():
            return FileResponse(target)
        if path and Path(path).suffix:
            raise APIError("Not found", 404, code="not_found")
        index = web_dist / "index.html"
        if index.is_file():
            return FileResponse(index)
        raise APIError("Frontend build is unavailable", 404, code="not_found")

    return app
