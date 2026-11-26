"""ctypes wrapper for the standalone Rust CUDA direct-stencil migrator.

The shared library is built from ``chasing_model/scripts/rust_gpu_stencil`` and has no
dependency on natal or torch.  It is loaded by path so the same ``.so`` works
under the natal virtualenv and the conda GPU Python.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_LIB = HERE / "rust_gpu_stencil" / "target" / "release" / "libgpu_stencil_rs.so"
ALT_LIB = HERE.parents[2] / ".venv" / "gpu_stencil_target" / "release" / "libgpu_stencil_rs.so"


def _library_path() -> Path:
    override = os.environ.get("GPU_STENCIL_RS_LIB")
    if override:
        return Path(override)
    return DEFAULT_LIB if DEFAULT_LIB.exists() else ALT_LIB


class GpuStencilMigrator:
    """Persistent CUDA stencil migrator backed by the Rust cdylib."""

    def __init__(
        self,
        rows: int,
        cols: int,
        n_planes: int,
        kernel: np.ndarray,
        lib_path: str | Path | None = None,
    ) -> None:
        self.rows = int(rows)
        self.cols = int(cols)
        self.n_planes = int(n_planes)
        self.n = self.rows * self.cols
        self.total = self.n_planes * self.n
        kernel_array = np.ascontiguousarray(kernel, dtype=np.float32)
        if kernel_array.ndim != 2 or kernel_array.shape[0] != kernel_array.shape[1]:
            raise ValueError("kernel must be a square 2D array")
        if kernel_array.shape[0] % 2 != 1:
            raise ValueError("kernel size must be odd")
        self.k = int(kernel_array.shape[0])
        self._lib = ctypes.CDLL(str(lib_path) if lib_path else str(_library_path()))
        self._configure(self._lib)
        handle = ctypes.c_void_p()
        status = self._lib.gpu_stencil_create(
            self.rows,
            self.cols,
            self.n_planes,
            kernel_array.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(kernel_array.size),
            self.k,
            ctypes.byref(handle),
        )
        if status != 0:
            raise RuntimeError(self._error_message(status))
        self._handle = handle

    @staticmethod
    def _configure(lib: ctypes.CDLL) -> None:
        lib.gpu_stencil_create.argtypes = [
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_uint,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.gpu_stencil_create.restype = ctypes.c_int
        lib.gpu_stencil_upload.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.gpu_stencil_upload.restype = ctypes.c_int
        lib.gpu_stencil_run.argtypes = [
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_uint64,
            ctypes.c_uint64,
        ]
        lib.gpu_stencil_run.restype = ctypes.c_int
        lib.gpu_stencil_download.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.gpu_stencil_download.restype = ctypes.c_int
        lib.gpu_stencil_destroy.argtypes = [ctypes.c_void_p]
        lib.gpu_stencil_destroy.restype = None
        lib.gpu_stencil_last_error.argtypes = [
            ctypes.POINTER(ctypes.c_char),
            ctypes.c_size_t,
        ]
        lib.gpu_stencil_last_error.restype = ctypes.c_size_t

    def _error_message(self, status: int) -> str:
        buffer = ctypes.create_string_buffer(1024)
        self._lib.gpu_stencil_last_error(buffer, len(buffer))
        message = buffer.value.decode("utf-8", errors="replace")
        return message or f"gpu_stencil_rs failed with status {status}"

    def _check(self, status: int) -> None:
        if status != 0:
            raise RuntimeError(self._error_message(status))

    def upload(self, fields: np.ndarray) -> None:
        """Upload a ``(n_planes, rows*cols)`` or flat f32 field."""
        values = np.ascontiguousarray(fields, dtype=np.float32).reshape(-1)
        if values.size != self.total:
            raise ValueError(f"expected {self.total} values, got {values.size}")
        self._check(
            self._lib.gpu_stencil_upload(
                self._handle,
                values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        )

    def run(self, rate: float, seed: int, tick: int) -> None:
        """Run one migration tick on the uploaded field."""
        self._check(
            self._lib.gpu_stencil_run(
                self._handle,
                float(rate),
                int(seed) & 0xFFFF_FFFF_FFFF_FFFF,
                int(tick) & 0xFFFF_FFFF_FFFF_FFFF,
            )
        )

    def download(self) -> np.ndarray:
        """Download the last result as ``(n_planes, rows*cols)`` float32."""
        out = np.empty(self.total, dtype=np.float32)
        self._check(
            self._lib.gpu_stencil_download(
                self._handle,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        )
        return out.reshape(self.n_planes, self.n)

    def migrate(self, fields: np.ndarray, rate: float, seed: int, tick: int) -> np.ndarray:
        """Upload, run one tick, and download."""
        self.upload(fields)
        self.run(rate, seed, tick)
        return self.download()

    def close(self) -> None:
        """Release the CUDA resources held by this migrator."""
        handle = getattr(self, "_handle", None)
        if handle:
            self._lib.gpu_stencil_destroy(handle)
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
