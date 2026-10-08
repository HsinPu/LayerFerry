"""Compare LayerFerry's first greedy completion with an independent llama.cpp.

This is a correctness check, not a matched performance benchmark. By default the
native reference runs on CPU so it does not contend with the live GPU service.
Only this script's subprocesses are created; no existing service is stopped.
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

from transformers import AutoTokenizer
from layerferry.models.adapters.registry import get_adapter


DEFAULT_LLAMA_DIR = Path(
    r"C:\Users\win10\Desktop\LocalLLM\llamacpp\llama-cuda12.4-20261001-103010-e3013662"
)


def digest(path: Path) -> str:
    sha256 = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            sha256.update(block)
    return sha256.hexdigest()


def run(command: list[str], timeout: float, records: list[dict]) -> subprocess.CompletedProcess:
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith("LLAMA_ARG_")}
    started = time.perf_counter()
    result = subprocess.run(
        command, cwd=str(Path(command[0]).parent), env=environment,
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    records.append({"command": command, "returncode": result.returncode,
                    "wall_seconds": time.perf_counter() - started,
                    "stdout": result.stdout, "stderr": result.stderr})
    if result.returncode:
        raise RuntimeError(f"Native command failed with exit code {result.returncode}")
    return result


def completion_text(stdout: str) -> tuple[str, bool]:
    """Remove the noninteractive completion CLI's terminal EOG decoration.

    Native completion.cpp emits this literal separately from sampled token
    pieces (7fe450e19, lines 839-841). Raw stdout remains in the receipt.
    Do not remove interior markers or any model-content spaces.
    """
    text = stdout.strip("\r\n")
    marker = " [end of text]"
    removed = text.endswith(marker)
    return (text[:-len(marker)] if removed else text), removed


def first_difference(left: list[int], right: list[int]) -> dict | None:
    for index in range(max(len(left), len(right))):
        lhs = left[index] if index < len(left) else None
        rhs = right[index] if index < len(right) else None
        if lhs != rhs:
            return {"index": index, "official_token": lhs, "native_token": rhs}
    return None


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama-dir", type=Path, default=DEFAULT_LLAMA_DIR)
    parser.add_argument("--source", type=Path, default=project_root / "reports" / "first-inference.json")
    parser.add_argument("--output", type=Path, default=project_root / "reports" / "reference.json")
    parser.add_argument("--gpu-layers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()
    if args.gpu_layers < 0 or args.threads < 1 or args.timeout <= 0:
        parser.error("gpu-layers must be nonnegative; threads and timeout must be positive")
    records: list[dict] = []
    report = {
        "created": datetime.now(timezone.utc).isoformat(),
        "purpose": "Independent same-GGUF greedy text correctness check; not a performance comparison",
        "status": "error", "source_report": str(args.source.resolve()),
        "processes": records,
        "limitations": [
            "One short greedy prompt does not establish full model or numerical equivalence.",
            "llama.cpp uses native quantized kernels; LayerFerry dequantizes into FP16 before Torch matmul.",
            "Completion token IDs are re-encoded with the official tokenizer, not exposed by the completion CLI.",
            "CLI display newlines and its terminal [end of text] decoration are removed; raw stdout is retained.",
        ],
    }
    try:
        source = json.loads(args.source.read_text(encoding="utf-8"))
        model_setting = source["config"]["model"]
        model_path = Path(model_setting["local_path"])
        if not model_path.is_absolute():
            model_path = project_root / model_path
        tokenizer_path = Path(model_setting["tokenizer_path"])
        if not tokenizer_path.is_absolute():
            tokenizer_path = project_root / tokenizer_path
        completion = args.llama_dir / "llama-completion.exe"
        tokenize = args.llama_dir / "llama-tokenize.exe"
        for path in (model_path, completion, tokenize, tokenizer_path / "tokenizer_config.json"):
            if not path.is_file():
                raise FileNotFoundError(path)
        fingerprint = digest(model_path)
        expected = source["model"]["model"]["sha256"]
        if fingerprint != expected:
            raise ValueError("Reference GGUF fingerprint differs from the LayerFerry report")
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path, local_files_only=True, trust_remote_code=False,
        )
        prompt = get_adapter(model_setting["adapter"]).format_prompt(
            tokenizer, source["prompt"], tokenize=False)
        output_limit = source.get("request_options", {}).get("max_tokens", source["result"]["completion_tokens"])
        if type(output_limit) is not int or output_limit < 1:
            raise ValueError("Source output token limit must be positive")
        official_ids = tokenizer.encode(prompt, add_special_tokens=False)
        report.update({
            "model": {"path": str(model_path.resolve()), "sha256": fingerprint,
                      "revision": model_setting["revision"]},
            "template": {"source": str((tokenizer_path / "tokenizer_config.json").resolve()),
                         "official_chat_template": tokenizer.chat_template,
                         "rendered_prompt": prompt, "official_prompt_ids": official_ids,
                         "official_prompt_tokens": len(official_ids),
                         "layerferry_prompt_tokens": source["result"]["prompt_tokens"]},
            "parameters": {"temperature": 0, "max_tokens": output_limit, "seed": 42,
                           "context": source["config"]["runtime"]["max_context"],
                           "gpu_layers": args.gpu_layers, "threads": args.threads,
                           "kv_dtype": "f16", "flash_attention": False},
            "layerferry": {"output": source["output"],
                           "completion_tokens": source["result"]["completion_tokens"],
                           "finish_reason": source["result"]["finish_reason"]},
        })
        version = run([str(completion), "--version"], args.timeout, records)
        report["native_build"] = (version.stdout + version.stderr).strip()
        with tempfile.TemporaryDirectory(prefix="layerferry-reference-") as temporary:
            prompt_file = Path(temporary) / "prompt.txt"
            prompt_file.write_text(prompt, encoding="utf-8", newline="")
            token_result = run([
                str(tokenize), "--model", str(model_path), "--file", str(prompt_file),
                "--ids", "--no-bos", "--device", "none", "--gpu-layers", "0",
                "--fit", "off", "--log-colors", "off", "--offline",
            ], args.timeout, records)
            match = re.search(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]", token_result.stdout)
            if not match:
                raise RuntimeError("Native tokenizer did not return a token ID list")
            native_ids = ast.literal_eval(match.group())
            template = report["template"]
            template.update(native_prompt_ids=native_ids, native_prompt_tokens=len(native_ids),
                            token_ids_match=official_ids == native_ids,
                            first_difference=first_difference(official_ids, native_ids))
            if official_ids != native_ids or len(official_ids) != source["result"]["prompt_tokens"]:
                raise RuntimeError("Prompt token IDs/count differ; do not compare unequal prompts")
            command = [
                # Text --file strips the final newline in this native build.
                str(completion), "--model", str(model_path), "--binary-file", str(prompt_file),
                "--no-conversation", "--no-display-prompt", "--simple-io", "--no-escape",
                "--samplers", "temperature", "--temp", "0", "--seed", "42", "--predict", str(output_limit),
                "--ctx-size", str(source["config"]["runtime"]["max_context"]),
                "--batch-size", "128", "--ubatch-size", "128", "--threads", str(args.threads),
                "--gpu-layers", str(args.gpu_layers), "--device", "none" if args.gpu_layers == 0 else "CUDA0",
                "--fit", "off", "--flash-attn", "off", "--cache-type-k", "f16", "--cache-type-v", "f16",
                "--override-kv", "tokenizer.ggml.add_bos_token=bool:false,tokenizer.ggml.add_eos_token=bool:false",
                "--log-colors", "off", "--color", "off", "--verbose-prompt", "--offline",
            ]
            if args.gpu_layers == 0:
                command += ["--no-kv-offload", "--no-op-offload"]
            reference = run(command, args.timeout, records)
        generation_ids = [int(value) for value in re.findall(r"\b(\d+)\s+->\s*'", reference.stderr)]
        prompt_count_match = re.search(r"number of tokens in prompt\s*=\s*(\d+)", reference.stderr)
        report["template"].update(
            native_generation_prompt_ids=generation_ids,
            native_generation_prompt_tokens=int(prompt_count_match.group(1)) if prompt_count_match else None,
            generation_token_ids_match=generation_ids == official_ids,
            generation_first_difference=first_difference(official_ids, generation_ids),
        )
        if generation_ids != official_ids:
            raise RuntimeError("Native generation transformed the prompt; token IDs differ from the official template")
        output, eog_marker_removed = completion_text(reference.stdout)
        output_ids = tokenizer.encode(output, add_special_tokens=False)
        layerferry_ids = tokenizer.encode(source["output"], add_special_tokens=False)
        report["native"] = {"output": output, "output_ids_reencoded": output_ids,
                            "output_tokens_reencoded": len(output_ids),
                            "backend": "CPU" if args.gpu_layers == 0 else "CUDA",
                            "cli_eog_marker_removed": eog_marker_removed,
                            "cli_eog_marker_source": "https://github.com/ggml-org/llama.cpp/blob/7fe450e19/tools/completion/completion.cpp#L839-L841"}
        report["comparison"] = {"text_exact_match": output == source["output"],
                                "reencoded_output_ids_match": output_ids == layerferry_ids,
                                "layerferry_output_ids_reencoded": layerferry_ids,
                                "requested_output_limit": output_limit,
                                "source_completion_within_limit": 0 < source["result"]["completion_tokens"] <= output_limit}
        report["status"] = "pass" if (
            report["comparison"]["text_exact_match"] and report["comparison"]["reencoded_output_ids_match"]
            and report["comparison"]["source_completion_within_limit"]
        ) else "mismatch"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": report["status"], "report": str(args.output.resolve()),
                      "comparison": report.get("comparison"), "error": report.get("error")}, ensure_ascii=False))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit("Historical helper only. Use scripts/validate_flash_model.py for the supported Flash-Next model.")
