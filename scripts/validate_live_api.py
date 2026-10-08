r"""Validate the real local LayerFerry deployment and save an evidence report.

Run with the project's environment after the model is ready:
    .venv\Scripts\python.exe scripts\validate_live_api.py
All generations are short (4-8 output tokens). No model is mocked.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx
from openai import OpenAI


PROMPT = [{"role": "user", "content": "Reply with the single word hello."}]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def usage_dict(usage: Any) -> dict[str, Any]:
    result = usage.model_dump() if hasattr(usage, "model_dump") else usage
    require(isinstance(result, dict), "Missing engine usage")
    prompt = result.get("prompt_tokens")
    completion = result.get("completion_tokens")
    total = result.get("total_tokens")
    require(isinstance(prompt, int) and prompt > 0, "Invalid prompt token count")
    require(isinstance(completion, int) and completion > 0, "No generated tokens")
    require(total == prompt + completion, "Usage total does not match engine counts")
    return result


def read_sse(response: httpx.Response, stop_after_content: bool = False) -> dict[str, Any]:
    response.raise_for_status()
    require("text/event-stream" in response.headers.get("content-type", ""), "Wrong SSE content type")
    content: list[str] = []
    usage = None
    finished = None
    done = False
    role = None
    identifiers: set[tuple[str, str, int]] = set()
    data_lines: list[str] = []
    chunks = 0
    for line in response.iter_lines():
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip(" "))
            continue
        if line or not data_lines:
            continue
        data = "\n".join(data_lines)
        data_lines.clear()
        if data == "[DONE]":
            done = True
            break
        chunk = json.loads(data)
        require("error" not in chunk, f"Engine SSE error: {chunk.get('error')}")
        require(chunk.get("object") == "chat.completion.chunk", "Wrong SSE object")
        identifiers.add((chunk["id"], chunk["model"], chunk["created"]))
        chunks += 1
        for choice in chunk["choices"]:
            delta = choice.get("delta", {})
            if delta.get("role"):
                role = delta["role"]
            if delta.get("content"):
                content.append(delta["content"])
            if choice.get("finish_reason"):
                finished = choice["finish_reason"]
        if chunk.get("usage") is not None:
            require(chunk["choices"] == [], "Usage chunk must have empty choices")
            usage = usage_dict(chunk["usage"])
        if stop_after_content and content:
            break
    text = "".join(content)
    require(bool(text.strip()), "SSE returned no actual text")
    require(role == "assistant", "SSE must begin with the assistant role")
    require(len(identifiers) == 1, "SSE metadata changed within a request")
    if not stop_after_content:
        require(done, "SSE ended without [DONE]")
        require(finished in ("stop", "length"), "Missing standard finish_reason")
        require(usage is not None, "Missing final usage chunk")
    return {"text": text, "usage": usage, "finish_reason": finished, "done": done, "chunks": chunks, "request_id": response.headers.get("x-request-id"), "metadata": list(identifiers)[0]}


def run(base_url: str, report_path: Path, timeout: float) -> int:
    started = time.monotonic()
    report: dict[str, Any] = {"started_at": datetime.now(timezone.utc).isoformat(), "base_url": base_url, "real_model": True, "checks": []}
    transport = httpx.Client(timeout=httpx.Timeout(timeout, connect=10.0), follow_redirects=False)
    sdk = OpenAI(base_url=f"{base_url}/v1", api_key="local", timeout=timeout, max_retries=0)

    def check(name: str, action: Callable[[], Any]) -> Any:
        before = time.monotonic()
        try:
            detail = action()
            result = {"name": name, "passed": True, "elapsed_seconds": round(time.monotonic() - before, 3), "detail": detail}
        except Exception as error:
            result = {"name": name, "passed": False, "elapsed_seconds": round(time.monotonic() - before, 3), "error": f"{type(error).__name__}: {error}"}
            detail = None
        report["checks"].append(result)
        print(f"{'PASS' if result['passed'] else 'FAIL'} {name} ({result['elapsed_seconds']} s)", flush=True)
        if not result["passed"]:
            print(result["error"], flush=True)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return detail

    def get(path: str) -> dict[str, Any]:
        response = transport.get(f"{base_url}{path}")
        response.raise_for_status()
        return response.json()

    def discovery() -> dict[str, Any]:
        status = get("/api/status")
        require(status.get("ready") is True, "Model is not ready")
        require(isinstance(status.get("queue_length"), int), "Missing queue length")
        health = get("/health")
        about = get("/api/about")
        require(about["model"]["weight_format"].lower() == "gguf", "Deployment is not a GGUF model")
        require(about["model"]["quantization"], "Missing real quantization")
        require(about["model"]["max_context"] > 0, "Missing effective context")
        require(about["capabilities"]["chat"] and about["capabilities"]["streaming"], "Text chat / streaming not enabled")
        metrics = get("/api/metrics")
        require("cache" in metrics["engine"] and "context" in metrics["engine"], "Missing engine metrics")
        require(all(key in metrics["hardware"] for key in ("gpu", "cpu", "ram", "disk")), "Missing hardware groups")
        models = sdk.models.list()
        ids = [model.id for model in models.data]
        require(about["model"]["id"] in ids, "About model ID is not advertised by the SDK")
        model = sdk.models.retrieve(about["model"]["id"])
        require(model.id == about["model"]["id"], "Single-model endpoint mismatch")
        return {"status": status, "health": health, "about": about, "metrics": metrics, "model_ids": ids}

    info = check("discovery_models_health_status_metrics_about", discovery)
    if info is None:
        report["passed"] = False
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        sdk.close(); transport.close()
        return 1
    model_id = info["about"]["model"]["id"]

    def nonstream() -> dict[str, Any]:
        response = sdk.chat.completions.create(model=model_id, messages=PROMPT, max_tokens=4, temperature=0, extra_body={"top_k": 0})
        require(response.object == "chat.completion", "Wrong nonstream object")
        budget_response = transport.post(f"{base_url}/api/token-budget", json={"model": model_id, "messages": PROMPT, "max_tokens": 4})
        budget_response.raise_for_status()
        require(budget_response.json()["prompt_tokens"] == response.usage.prompt_tokens,
                "Preflight count disagrees with actual generation usage")
        choice = response.choices[0]
        require(choice.message.role == "assistant", "Wrong response role")
        require(bool(choice.message.content and choice.message.content.strip()), "No actual nonstream text")
        require(choice.finish_reason in ("stop", "length"), "Wrong finish_reason")
        usage = usage_dict(response.usage)
        require(usage["completion_tokens"] <= 4, "Ignored output budget")
        return {"id": response.id, "model": response.model, "text": choice.message.content, "usage": usage, "finish_reason": choice.finish_reason}

    def raw_stream() -> dict[str, Any]:
        with transport.stream("POST", f"{base_url}/v1/chat/completions", json={"model": model_id, "messages": PROMPT, "max_tokens": 4, "temperature": 0, "top_k": 0, "stream": True, "stream_options": {"include_usage": True}}, headers={"X-LayerFerry-Source": "api"}) as response:
            result = read_sse(response)
        require(result["usage"]["completion_tokens"] <= 4, "SSE ignored output budget")
        require(bool(result["request_id"]), "Missing x-request-id")
        return result

    def sdk_stream() -> dict[str, Any]:
        parts: list[str] = []
        usage = None
        finish = None
        ids: set[str] = set()
        with sdk.chat.completions.create(model=model_id, messages=PROMPT, max_tokens=4, temperature=0, stream=True, stream_options={"include_usage": True}, extra_body={"top_k": 0}) as chunks:
            for chunk in chunks:
                ids.add(chunk.id)
                for choice in chunk.choices:
                    if choice.delta.content:
                        parts.append(choice.delta.content)
                    if choice.finish_reason:
                        finish = choice.finish_reason
                if chunk.usage:
                    usage = usage_dict(chunk.usage)
        require(bool("".join(parts).strip()), "SDK SSE returned no actual text")
        require(usage is not None and usage["completion_tokens"] <= 4, "SDK final usage missing or over budget")
        require(len(ids) == 1 and finish in ("stop", "length"), "SDK SSE metadata / finish mismatch")
        return {"text": "".join(parts), "usage": usage, "finish_reason": finish, "id": list(ids)[0]}

    def token_budget_check() -> dict[str, Any]:
        before = get("/api/requests?limit=20")["data"]
        response = transport.post(f"{base_url}/api/token-budget", json={"model": model_id, "messages": PROMPT, "max_tokens": 4})
        response.raise_for_status()
        budget = response.json()
        require(budget["fits"] is True and budget["prompt_tokens"] > 0, "Invalid exact token count")
        require(budget["total_tokens"] == budget["prompt_tokens"] + 4, "Output reserve missing")
        overflow = transport.post(f"{base_url}/api/token-budget", json={"model": model_id, "messages": PROMPT, "max_tokens": budget["max_context"]}).json()
        require(overflow["fits"] is False and overflow["excess_tokens"] == budget["prompt_tokens"], "Wrong overflow preview")
        after = get("/api/requests?limit=20")["data"]
        require([row["id"] for row in before] == [row["id"] for row in after], "Budget endpoint submitted generation")
        return {"budget": budget, "overflow": overflow}

    def context_error() -> dict[str, Any]:
        context = info["about"]["model"]["max_context"]
        response = transport.post(f"{base_url}/v1/chat/completions", json={"model": model_id, "messages": [{"role": "user", "content": "hello " * (context * 2)}], "max_tokens": 4})
        require(response.status_code == 400, f"Expected context HTTP400, got {response.status_code}")
        error = response.json()
        require(isinstance(error.get("error", {}).get("message"), str), "Missing OpenAI error envelope")
        require(error["error"].get("code") == "context_length_exceeded", "Wrong context error code")
        return {"status_code": response.status_code, "error": error}

    def cancel_then_next() -> dict[str, Any]:
        with transport.stream("POST", f"{base_url}/v1/chat/completions", json={"model": model_id, "messages": [{"role": "user", "content": "Count from one to eight, one number at a time."}], "max_tokens": 8, "temperature": 0, "top_k": 0, "stream": True, "stream_options": {"include_usage": True}}) as response:
            partial = read_sse(response, stop_after_content=True)
        # Closing the HTTP body disconnects the client. Subsequent work must use
        # its own KV and remain usable after any already-submitted GPU work.
        deadline = time.monotonic() + min(timeout, 60.0)
        cancelled = None
        after_cancel = None
        while time.monotonic() < deadline:
            rows = get("/api/requests?limit=20")["data"]
            cancelled = next((row for row in rows if row["id"] == partial["request_id"]), None)
            after_cancel = get("/api/status")
            if cancelled and cancelled["status"] == "cancelled" and after_cancel.get("request_id") != partial["request_id"]:
                break
            if cancelled and cancelled["status"] in ("completed", "error"):
                break
            time.sleep(.25)
        require(cancelled is not None and cancelled["status"] == "cancelled", f"Disconnect was not cancelled: {cancelled}")
        require(after_cancel is not None and after_cancel.get("request_id") != partial["request_id"], "Cancelled request still owns the worker after cleanup timeout")
        following = nonstream()
        return {"partial": partial, "cancelled_request": cancelled, "status_after_cleanup": after_cancel, "next_request": following}

    try:
        check("openai_sdk_nonstream_actual_text_usage", nonstream)
        check("raw_sse_actual_text_usage_done", raw_stream)
        check("openai_sdk_sse_actual_text_usage", sdk_stream)
        check("token_budget_exact_without_generation", token_budget_check)
        check("context_overflow_http400", context_error)
        check("disconnect_cancel_then_next_request", cancel_then_next)
        check("final_requests_metrics", lambda: {"requests": get("/api/requests?limit=20"), "status": get("/api/status"), "metrics": get("/api/metrics")})
    finally:
        sdk.close(); transport.close()
    report["passed"] = all(item["passed"] for item in report["checks"])
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    report["elapsed_seconds"] = round(time.monotonic() - started, 3)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Report: {report_path}", flush=True)
    return 0 if report["passed"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8083")
    parser.add_argument("--report", type=Path, default=Path(__file__).resolve().parents[1] / "reports" / "live-api.json")
    parser.add_argument("--timeout", type=float, default=900.0, help="Read timeout for slow real inference")
    args = parser.parse_args()
    return run(args.base_url.rstrip("/"), args.report.resolve(), args.timeout)


if __name__ == "__main__":
    sys.exit(main())
