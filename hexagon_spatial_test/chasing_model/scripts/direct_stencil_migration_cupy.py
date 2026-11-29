"""CuPy RawKernel implementation of the direct stencil stochastic migration.

The CUDA source is shared with the Rust cdylib (``gpu_stencil_kernels.cu``).
Python only performs upload, two kernel launches, and download; this is the
custom-CUDA counterpart to the Rust backend, not a PyTorch tensor prototype.

The backend is f32, continuous-sampling, non-wrapping, and uses one scalar
migration rate, matching the current ``compare_stencil_demo.py`` protocol.
"""

from __future__ import annotations

from pathlib import Path

import cupy as cp
import direct_stencil_migration as cpu_core
import numpy as np

SOURCE_PATH = Path(__file__).with_name("gpu_stencil_kernels.cu")


class CuPyStencilMigrator:
    """Persistent CUDA direct-stencil migrator backed by CuPy RawKernel."""

    def __init__(
        self,
        rows: int,
        cols: int,
        n_planes: int,
        kernel: np.ndarray,
    ) -> None:
        self.rows = int(rows)
        self.cols = int(cols)
        self.n_planes = int(n_planes)
        self.n = self.rows * self.cols
        self.total = self.n_planes * self.n
        if self.rows <= 0 or self.cols <= 0 or self.n_planes <= 0:
            raise ValueError("rows, cols, and n_planes must be positive")
        kernel_array = np.ascontiguousarray(kernel, dtype=np.float32)
        if kernel_array.ndim != 2 or kernel_array.shape[0] != kernel_array.shape[1]:
            raise ValueError("kernel must be a square 2D array")
        if kernel_array.shape[0] % 2 != 1:
            raise ValueError("kernel size must be odd")
        self.k = int(kernel_array.shape[0])
        z_host = cpu_core.source_normalizers(self.rows, self.cols, kernel_array)
        self._source = SOURCE_PATH.read_text(encoding="utf-8")
        self._module = cp.RawModule(
            code=self._source,
            options=("--std=c++11",),
            backend="nvrtc",
        )
        self._prepare = self._module.get_function("stencil_prepare")
        self._gather = self._module.get_function("stencil_gather")
        self.kernel = cp.asarray(kernel_array.reshape(-1), dtype=cp.float32)
        self.z = cp.asarray(np.asarray(z_host, dtype=np.float32), dtype=cp.float32)
        self.ind = cp.zeros(self.total, dtype=cp.float32)
        self.out = cp.zeros(self.total, dtype=cp.float32)
        self.obuf = cp.zeros(self.total, dtype=cp.float32)
        self.sbuf = cp.zeros(self.total, dtype=cp.float32)

    def upload(self, fields: np.ndarray) -> None:
        """Upload a ``(n_planes, rows*cols)`` or flat field."""
        values = np.ascontiguousarray(fields, dtype=np.float32).reshape(-1)
        if values.size != self.total:
            raise ValueError(f"expected {self.total} values, got {values.size}")
        if not np.isfinite(values).all():
            raise ValueError("fields contain non-finite values")
        self.ind[...] = cp.asarray(values, dtype=cp.float32)

    def run(self, rate: float, seed: int, tick: int) -> None:
        """Launch the two stencil kernels and synchronize."""
        rate = float(rate)
        if not np.isfinite(rate) or not 0.0 <= rate <= 1.0:
            raise ValueError("rate must be finite and in [0, 1]")
        a0, a1 = cpu_core._role_key(int(seed), cpu_core.ROLE_OUTBOUND_A)
        b0, b1 = cpu_core._role_key(int(seed), cpu_core.ROLE_OUTBOUND_B)
        g0, g1 = cpu_core._role_key(int(seed), cpu_core.ROLE_GAMMA)
        rows = np.int32(self.rows)
        cols = np.int32(self.cols)
        planes = np.int32(self.n_planes)
        k = np.int32(self.k)
        rate32 = np.float32(rate)
        tick64 = np.uint64(int(tick))
        threads = 256
        blocks = (self.total + threads - 1) // threads
        self._prepare(
            (blocks,),
            (threads,),
            (
                self.ind,
                self.kernel,
                self.z,
                self.out,
                self.obuf,
                self.sbuf,
                rows,
                cols,
                planes,
                k,
                rate32,
                tick64,
                np.uint32(a0),
                np.uint32(a1),
                np.uint32(b0),
                np.uint32(b1),
                np.uint32(g0),
                np.uint32(g1),
            ),
        )
        self._gather(
            (blocks,),
            (threads,),
            (
                self.ind,
                self.kernel,
                self.z,
                self.obuf,
                self.sbuf,
                self.out,
                rows,
                cols,
                planes,
                k,
                tick64,
                np.uint32(g0),
                np.uint32(g1),
            ),
        )
        cp.cuda.runtime.deviceSynchronize()

    def download(self) -> np.ndarray:
        """Download the last result as ``(n_planes, rows*cols)`` float32."""
        return cp.asnumpy(self.out).reshape(self.n_planes, self.n)

    def migrate(self, fields: np.ndarray, rate: float, seed: int, tick: int) -> np.ndarray:
        """Upload, run one tick, and download."""
        self.upload(fields)
        self.run(rate, seed, tick)
        return self.download()
