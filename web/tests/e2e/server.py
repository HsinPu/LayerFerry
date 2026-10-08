"""Deterministic HTTP fixture for UI regression. No model or CUDA computation."""
from pathlib import Path
import argparse
import time

import uvicorn

from layerferry.runtime.context import ContextLengthExceeded
from layerferry.serving.api import create_app


class UIEngine:
    model_id = "ui-test-model"
    ready = True

    def __init__(self, max_context=1024, token_padding=0, revision=None):
        self.sequence = 0
        self.max_context = max_context
        self.token_padding = token_padding
        self.revision = revision

    def count_tokens(self, messages):
        # Deliberately deterministic fixture units, not a claimed model tokenizer.
        return 12 + self.token_padding + sum(len(message["content"]) + len(message["role"]) for message in messages)

    def validate_request(self, messages, options):
        count = self.count_tokens(messages)
        if count + options["max_tokens"] > self.max_context:
            raise ContextLengthExceeded(count, options["max_tokens"], self.max_context)

    def generate(self, messages, options, cancel, request_id, source="api"):
        self.sequence += 1
        answer = f"測試回答 {self.sequence}。"
        yield {"type": "token", "content": answer}
        if "慢速取消fixture" in messages[-1]["content"]:
            while not cancel.wait(0.05):
                yield {"type": "token", "content": "繼續 "}
            raise InterruptedError()
        time.sleep(0.02)
        yield {"type": "end", "prompt_tokens": self.count_tokens(messages), "completion_tokens": 2,
               "finish_reason": "stop"}

    def status(self):
        return {"state": "Idle", "ready": self.ready}

    def metrics(self):
        return {"cache": {}, "context": {"max_context": self.max_context, "used_tokens": 0, "kv_allocated_bytes": 0}}

    def about(self):
        return {"version": "ui-fixture", "model": {"id": self.model_id, "max_context": self.max_context,
            "vocab_size": 50000, "source_repo": "test-fixture", "revision": self.revision, "sha256": None,
            "adapter": "fixture", "quantization": "fixture", "weight_format": "fixture", "compute_dtype": "fixture"},
            "runtime": {"device": "cuda:0", "prefill_chunk_tokens": 128, "active_requests": 1},
            "expert_cache": {"capacity_gib": 0, "storage": "fixture", "policy": "fixture"}}

    def unload(self):
        self.ready = False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--token-padding", type=int, default=0)
    parser.add_argument("--revision")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    config = {"serving": {"web_dist": str(root / "web/dist")}, "sampling": {"max_tokens": 8}}
    uvicorn.run(create_app(UIEngine(args.context, args.token_padding, args.revision), config), host="127.0.0.1", port=args.port, log_level="error")
