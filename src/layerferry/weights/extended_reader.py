"""An isolated gguf-py reader extension for GSQ-RCO Q2_0 (type 42).

No enum or global third-party dispatch table is modified. Metadata parsing stays
in the pinned gguf-py version; tensor byte spans are validated by our loader.
"""
from __future__ import annotations
from enum import IntEnum
from math import prod
import gguf
import numpy as np
from gguf.gguf_reader import ReaderTensor
from .types import QUANT_LAYOUTS, packed_nbytes


class ExtraQuantType(IntEnum):
    Q2_0 = 42


class ExtendedGGUFReader(gguf.GGUFReader):
    def _build_tensors(self, start_offs, fields):
        tensors, names = [], set()
        for field in fields:
            _, name_data, _, dims, raw_type, offset = field.parts
            name = bytes(name_data).decode("utf-8")
            if name in names:
                raise ValueError(f"Duplicate GGUF tensor: {name}")
            names.add(name)
            type_id = int(raw_type[0])
            kind = ExtraQuantType.Q2_0 if type_id == 42 else gguf.GGMLQuantizationType(type_id)
            shape = tuple(int(x) for x in reversed(dims.tolist()))
            size = packed_nbytes(shape, kind.name)
            location = start_offs + int(offset[0])
            if location < start_offs or location + size > self.data.nbytes:
                raise ValueError(f"{name}: tensor exceeds file bounds")
            block, block_bytes = QUANT_LAYOUTS[kind.name]
            byte_shape = (*shape[:-1], shape[-1] // block * block_bytes)
            data = self._get(location, np.uint8, size).reshape(byte_shape)
            tensors.append(ReaderTensor(name=name, tensor_type=kind, shape=dims,
                n_elements=prod(shape), n_bytes=size, data_offset=location, data=data, field=field))
        self.tensors = tensors
