"""Read-only on-demand rows for a PLE table too large to expand in RAM."""
from __future__ import annotations
from threading import Lock
import numpy as np
from .types import packed_nbytes
from .quant_numpy import dequantize_numpy


class MappedRowTable:
    def __init__(self, path, offset, shape, quant_type):
        if len(shape) != 2:
            raise ValueError("A mapped row table must be two dimensional")
        self.shape,self.quant_type = shape,quant_type
        self.nbytes=packed_nbytes(shape,quant_type)
        self.row_bytes=packed_nbytes((shape[1],),quant_type)
        self._lock=Lock()
        self._data=np.memmap(path,dtype=np.uint8,mode="r",offset=offset,shape=(self.nbytes,))

    def rows(self, indices):
        ids=np.asarray(indices)
        if ids.ndim != 1 or ids.dtype.kind not in "iu":
            raise ValueError("Row IDs must be a one-dimensional integer sequence")
        with self._lock:
            if self._data is None:
                raise RuntimeError("Mapped row table is closed")
            if ids.size and (np.any(ids < 0) or np.any(ids >= self.shape[0])):
                raise ValueError("PLE row index out of range")
            result=np.empty((ids.size,self.shape[1]),dtype=np.float32)
            for index,row in enumerate(ids):
                start=int(row)*self.row_bytes
                result[index]=dequantize_numpy(self._data[start:start+self.row_bytes],self.quant_type,(self.shape[1],))
            return result

    def close(self):
        with self._lock:
            if self._data is not None:
                self._data._mmap.close()
                self._data=None
