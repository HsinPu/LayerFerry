# Historical OLMoE quantization helper; retired from the first-release CLI.
if __name__ == "__main__":
    raise SystemExit("Use the Flash-Next Q2_0 checks: pytest tests/unit/test_flash_weights.py")

import json
import sys
import time
from collections import Counter
from pathlib import Path

import gguf
import numpy as np
import torch

from layerferry.backends.torch_quant import dequantize
from layerferry.weights.store import GGUFModelStore
from layerferry.weights.types import QUANT_LAYOUTS
from layerferry.config import load_config


config = load_config()
path = config.resolve(config.model.local_path)
started = time.perf_counter()
store = GGUFModelStore(path)
report = {
    "torch": torch.__version__, "cuda": torch.version.cuda,
    "device": torch.cuda.get_device_name(0), "capability": torch.cuda.get_device_capability(0),
    "load_seconds": time.perf_counter() - started,
    "sha256": store.manifest.sha256, "file_size": store.manifest.file_size,
    "revision": store.manifest.revision, "source_repo": store.manifest.source_repo,
    "expert_count": len(store.experts), "expert_packed_bytes": store.expert_nbytes,
    "nonexpert_packed_bytes": store.nonexpert_nbytes,
    "tensor_type_counts": dict(Counter(t["quant_type"] for t in store.manifest.tensors)),
    "samples": [],
}
samples = [store.experts[key] for key in ((0, 0), (15, 63))]
samples.append(next(expert for expert in store.experts.values() if expert.down.quant_type == "Q4_K"))
for expert in samples:
    for projection in ("gate", "up", "down"):
        packed = getattr(expert, projection)
        block_size, type_size = QUANT_LAYOUTS[packed.quant_type]
        byte_shape = (*packed.shape[:-1], packed.shape[-1] // block_size * type_size)
        oracle = gguf.quants.dequantize(packed.data.reshape(byte_shape), gguf.GGMLQuantizationType[packed.quant_type])
        torch.cuda.reset_peak_memory_stats()
        raw = torch.from_numpy(packed.data.copy()).cuda()
        actual = dequantize(raw, packed.quant_type, packed.shape, dtype=torch.float32)
        error = float(np.max(np.abs(actual.cpu().numpy() - oracle)))
        assert error == 0, (packed.name, error)
        fp16 = dequantize(raw, packed.quant_type, packed.shape, dtype=torch.float16)
        np.testing.assert_array_equal(fp16.cpu().numpy(), oracle.astype(np.float16))
        report["samples"].append({
            "name": packed.name, "quant_type": packed.quant_type, "shape": packed.shape,
            "packed_bytes": packed.nbytes, "fp32_max_abs_error": error, "fp16_exact": True,
            "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        })
        del raw, actual, fp16
report["elapsed_seconds"] = time.perf_counter() - started
report_path = Path(sys.argv[1]) if len(sys.argv) > 1 else config.root / "reports/quant-parity.json"
report_path.parent.mkdir(parents=True, exist_ok=True)
report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
