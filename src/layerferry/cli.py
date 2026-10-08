"""Local inspect, infer and serve commands using LayerFerry's own runtime."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from threading import Event
import uuid

from layerferry.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(prog="layerferry")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--cache-gib", type=float)
    parser.add_argument("--context", type=int)
    parser.add_argument("--async-copy", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inspect")
    infer = sub.add_parser("infer")
    infer.add_argument("--prompt", default="What is the capital of France? Answer briefly.")
    infer.add_argument("--system", default="You are a helpful assistant.")
    infer.add_argument("--max-tokens", type=int, default=64)
    infer.add_argument("--temperature", type=float, default=0)
    infer.add_argument("--seed", type=int, default=42)
    infer.add_argument("--report", type=Path)
    serve = sub.add_parser("serve")
    serve.add_argument("--port", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config)
    if args.cache_gib is not None:
        config.expert_cache.capacity_gib = args.cache_gib
    if args.context is not None:
        config.runtime.max_context = args.context
    if args.async_copy:
        config.transfer.async_copy = True
    if getattr(args, "port", None) is not None:
        config.serving.port = args.port
    config.validate()
    if args.command == "inspect":
        from layerferry.weights.store import GGUFModelStore
        from layerferry.models.adapters.registry import get_adapter
        store = GGUFModelStore(config.resolve(config.model.local_path), config.resolve(config.model.prepared_dir),
                               config.model.expected_sha256, adapter=get_adapter(config.model.adapter))
        summary = store.inspect()
        summary.pop("tensors", None)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    from layerferry.runtime.runner import Engine
    engine = Engine(config)
    engine.load()
    if args.command == "serve":
        import uvicorn
        from layerferry.serving.api import create_app
        uvicorn.run(create_app(engine, config), host=config.serving.host, port=config.serving.port,
                    workers=1, timeout_graceful_shutdown=5, access_log=False)
        return
    messages = [{"role": "system", "content": args.system}, {"role": "user", "content": args.prompt}]
    text, summary = "", None
    try:
        for event in engine.generate(messages, {"max_tokens": args.max_tokens, "temperature": args.temperature, "seed": args.seed},
                                     Event(), "cli-" + uuid.uuid4().hex, source="cli"):
            if event["type"] == "token":
                text += event["content"]
                print(event["content"], end="", flush=True)
            elif event["type"] == "end":
                summary = event
        print()
        report = {"config": config.to_dict(), "model": engine.about(), "prompt": messages,
                  "request_options": {"max_tokens": args.max_tokens, "temperature": args.temperature, "seed": args.seed},
                  "output": text, "result": summary, "cache_total": engine.cache.snapshot()}
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    finally:
        engine.unload()


if __name__ == "__main__":
    main()
