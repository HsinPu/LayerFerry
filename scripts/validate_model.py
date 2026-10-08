"""Actual GGUF generation parity across zero/cache/async and chunk boundaries."""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path
from threading import Event
import torch
from layerferry.config import load_config
from layerferry.memory.expert_cache import ExpertCache
from layerferry.runtime.runner import Engine


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--max-tokens", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not 1 <= args.max_tokens <= 64:
        parser.error("max-tokens must be between 1 and 64")
    config = load_config(args.config)
    config.expert_execution.mode = "gpu_only"
    config.expert_cache.capacity_gib = 0
    engine = Engine(config)
    engine.load()
    messages = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What is the capital of France? Answer briefly."}]
    rows = []
    baseline = None
    try:
        for name, capacity, chunk, asynchronous in [("zero-cache", 0, 128, False),
                ("half-gib-cache", 0.5, 128, False), ("packed-cache", 2, 128, False),
                ("async-chunked", 2, 16, True)]:
            torch.cuda.synchronize(engine.device)
            engine.cache = None
            gc.collect()
            torch.cuda.empty_cache()
            engine.config.expert_cache.capacity_gib = capacity
            engine.config.runtime.prefill_chunk_tokens = chunk
            engine.config.transfer.async_copy = asynchronous
            engine.cache = ExpertCache(engine.store.experts, engine.device, int(capacity * 1024**3),
                                       config.transfer.pinned_pool_mib * 1024**2, asynchronous)
            output, end = "", None
            for event in engine.generate(messages, {"max_tokens": args.max_tokens, "temperature": 0, "seed": 42},
                                         Event(), "model-check-" + name):
                if event["type"] == "token":
                    output += event["content"]
                elif event["type"] == "end":
                    end = event
            assert end is not None and output, name
            if baseline is None:
                baseline = output
            assert output == baseline, f"Generation mismatch: {name}: {output!r} vs {baseline!r}"
            row = {"case": name, "capacity_gib": capacity, "chunk_tokens": chunk,
                   "async_copy": asynchronous, "output": output, "result": end,
                   "cache": engine.cache.snapshot(), "matches_baseline": True}
            rows.append(row)
            print(json.dumps({"case": name, "output": output, "seconds": end["timings"]["total_seconds"]}), flush=True)
        report = {"passed": True, "model": engine.about(), "messages": messages, "cases": rows,
                  "scope": "Actual GGUF greedy generation equality; toy HF tests cover independent attention/router logits."}
        path = args.output or config.root / "reports/model-validation.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        engine.unload()


if __name__ == "__main__":
    main()
