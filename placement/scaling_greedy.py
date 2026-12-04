"""Compile the optional C++ greedy loop in a temporary directory for a large sweep."""
import ctypes
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from .heuristics import HEURISTICS, size_order


class GreedyKernel:
    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        lib = Path(self.tmp.name)/"pack.so"
        subprocess.run(["c++", "-std=c++11", "-O3", "-shared", "-fPIC",
                        str(Path(__file__).with_name("packing_kernel.cpp")), "-o", str(lib)], check=True)
        self.lib = ctypes.CDLL(str(lib))
        self.pack = self.lib.stage1_pack
        ptr = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
        self.pack.argtypes = [ctypes.c_int, ptr, ptr, ptr, ctypes.c_int, ptr]
        self.pack.restype = None

    def placements(self, demand, capacity):
        d, c = (np.ascontiguousarray(x, dtype=np.int64) for x in (demand, capacity))
        if np.any(d > c):
            raise ValueError("job exceeds node capacity")
        orders = [np.arange(len(d), dtype=np.int64), size_order(d, c).astype(np.int64)]
        out = {}
        for name in HEURISTICS:
            a = np.empty(len(d), dtype=np.int64)
            self.pack(len(d), d, c, orders[name.endswith("decreasing")], name.startswith("best"), a)
            out[name] = a
        return out
