"""Own packed experts in RAM and lazily decode nonexpert tensors once."""

from __future__ import annotations

import json
import re
from pathlib import Path
from threading import Lock
from typing import Any

import gguf
import numpy as np
import torch

from .gguf_loader import read_gguf
from .quant_numpy import dequantize_numpy
from .row_table import MappedRowTable
from .types import PackedExpert, PackedTensor, QUANT_LAYOUTS, packed_nbytes


class GGUFModelStore:
    def __init__(self, path: str | Path, prepared_dir: str | Path | None = None,
                 expected_sha256: str | None = None, *, adapter=None) -> None:
        self.path = Path(path).resolve()
        reader, self.metadata, self.manifest = read_gguf(self.path, expected_sha256, adapter=adapter)
        self.tensors: dict[str, PackedTensor] = {}
        self.experts: dict[tuple[int, int], PackedExpert] = {}
        self.row_tables: dict[str, MappedRowTable] = {}
        self._dense_cache: dict[str, torch.Tensor] = {}
        self._dense_lock = Lock()
        projections: dict[tuple[int, int], dict[str, PackedTensor]] = {}
        for tensor in reader.tensors:
            shape = tuple(int(dim) for dim in reversed(tensor.shape.tolist()))
            if tensor.name == "per_layer_token_embd.weight":
                self.row_tables[tensor.name] = MappedRowTable(tensor.source_path, tensor.data_offset, shape, tensor.tensor_type.name)
                continue
            raw = tensor.data.view(np.uint8).reshape(-1)
            match = re.fullmatch(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight", tensor.name)
            if match:
                layer, projection = int(match[1]), match[2]
                expert_bytes = packed_nbytes(shape[1:], tensor.tensor_type.name)
                for expert_id in range(self.manifest.n_experts):
                    start = expert_id * expert_bytes
                    packed = PackedTensor(
                        f"{tensor.name}[{expert_id}]", shape[1:], tensor.tensor_type.name,
                        raw[start:start + expert_bytes],
                    )
                    projections.setdefault((layer, expert_id), {})[projection] = packed
            else:
                self.tensors[tensor.name] = PackedTensor(tensor.name, shape, tensor.tensor_type.name, raw)
        for (layer, expert_id), tensors in projections.items():
            self.experts[layer, expert_id] = PackedExpert(layer, expert_id, **tensors)
        # Routed/dense packed weights own CPU allocations. PLE retains only its independent read-only row mapping.
        del reader
        if prepared_dir is not None:
            directory = Path(prepared_dir)
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / f"manifest-{self.manifest.sha256}.json"
            temporary = target.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(self.manifest.to_dict(), indent=2), encoding="utf-8")
            temporary.replace(target)

    @property
    def expert_nbytes(self) -> int:
        return sum(expert.nbytes for expert in self.experts.values())

    @property
    def nonexpert_nbytes(self) -> int:
        return sum(tensor.nbytes for tensor in self.tensors.values())

    def dense(self, name: str, device: str | torch.device = "cpu",
              dtype: torch.dtype = torch.float16) -> torch.Tensor:
        if dtype not in (torch.float16, torch.float32, torch.bfloat16):
            raise ValueError("Dense weights require a floating compute dtype")
        with self._dense_lock:
            if name not in self._dense_cache:
                packed = self.tensors[name]
                decoded = dequantize_numpy(packed.data, packed.quant_type, packed.shape)
                decoded = np.array(decoded, dtype=np.float32, copy=True, order="C")
                if not np.isfinite(decoded).all():
                    raise ValueError(f"{name}: non-finite dequantized weights")
                self._dense_cache[name] = torch.from_numpy(decoded)
            dense = self._dense_cache[name]
        converted = dense.to(device=device, dtype=dtype)
        if dtype == torch.float16 and torch.any(dense.abs() > torch.finfo(torch.float16).max).item():
            raise ValueError(f"{name}: weights overflow float16")
        return converted

    def inspect(self) -> dict[str, Any]:
        return {
            **self.manifest.to_dict(), "path": str(self.path),
            "expert_count": len(self.experts), "expert_packed_bytes": self.expert_nbytes,
            "nonexpert_packed_bytes": self.nonexpert_nbytes,
            "total_packed_bytes": self.expert_nbytes + self.nonexpert_nbytes,
            "dense_cpu_cache_bytes": sum(t.numel() * t.element_size() for t in self._dense_cache.values()),
            "expert_storage": "owned_immutable_ram", "expert_layout": "torch_row_major",
            "mapped_row_table_bytes": sum(t.nbytes for t in self.row_tables.values()),
            "row_table_storage": "read_only_mapped_rows" if self.row_tables else None,
        }

    def clear_dense_cache(self) -> None:
        """Release cached CPU oracle arrays after resident GPU weights are loaded.

        Live tensors previously returned to callers retain their own references.
        Immutable packed nonexpert sources remain available for an explicit reload.
        """
        with self._dense_lock:
            self._dense_cache.clear()

    def close(self) -> None:
        for table in self.row_tables.values():
            table.close()
        self.row_tables.clear()
        self.clear_dense_cache()
