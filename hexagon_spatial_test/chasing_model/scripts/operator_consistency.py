"""Operator-level consistency runner for CPU CSR / CuPy / Rust backends.

Produces ``results/operator_consistency.json`` with per-deme mean/variance,
lag covariance, conservation, and negative-value checks for every candidate
backend against the CPU CSR reference.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import compare_migration_models as reference
import consistency_metrics as metrics
import numpy as np
from direct_stencil_migration_cupy import CuPyStencilMigrator
from gpu_stencil_rs import GpuStencilMigrator

HERE = Path(__file__).resolve().parent.parent
RESULTS = HERE / "results"

CONFIGS = [
    {"name": "small", "arena": 15, "kernel_size": 7, "avd": 0.8, "reps": 100},
    {"name": "large", "arena": 31, "kernel_size": 11, "avd": 1.5, "reps": 50},
]


def _run_config(cfg: dict, seed: int = 0, low: int = 5, high: int = 26) -> dict:
    rows = cols = int(cfg["arena"])
    reps = int(cfg["reps"])
    n = rows * cols
    kernel = reference.hex_gaussian(int(cfg["kernel_size"]), float(cfg["avd"]))
    field = np.random.default_rng(seed).integers(low, high, size=(rows, cols)).astype(np.float64)
    csr = reference.build_csr(rows, cols, kernel)
    cupy = CuPyStencilMigrator(rows, cols, 1, kernel)
    rust = GpuStencilMigrator(rows, cols, 1, kernel)
    cpu_samples = np.empty((reps, n), dtype=np.float64)
    cupy_samples = np.empty_like(cpu_samples)
    rust_samples = np.empty_like(cpu_samples)
    timing = {"cpu": 0.0, "gpu_stencil": 0.0, "rust_stencil": 0.0}
    for rep in range(reps):
        rep_seed = seed + 1 + rep
        rng = np.random.default_rng(rep_seed)
        t0 = time.perf_counter()
        cpu_samples[rep] = reference.cpu_stochastic(field.ravel(), csr, 0.5, rng)
        timing["cpu"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        cupy_samples[rep] = cupy.migrate(field[None, :], 0.5, rep_seed, 0)[0]
        timing["gpu_stencil"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        rust_samples[rep] = rust.migrate(field[None, :], 0.5, rep_seed, 0)[0]
        timing["rust_stencil"] += time.perf_counter() - t0
    initial_total = float(field.sum())
    comparisons = {
        "gpu_stencil": metrics.operator_summary(
            cpu_samples, cupy_samples, rows, cols, initial_total=initial_total, seed=seed + 1
        ),
        "rust_stencil": metrics.operator_summary(
            cpu_samples, rust_samples, rows, cols, initial_total=initial_total, seed=seed + 2
        ),
    }
    repeated = cupy.migrate(field[None, :], 0.5, seed + 999, 0)
    repeated_again = cupy.migrate(field[None, :], 0.5, seed + 999, 0)
    return {
        "config": cfg,
        "seed": seed,
        "initial_total": initial_total,
        "rate": 0.5,
        "cpu_reference": "NumPy mirror of natal continuous CSR",
        "repeat_identical_gpu_stencil": bool(np.array_equal(repeated, repeated_again)),
        "timing_per_rep_seconds": {key: value / reps for key, value in timing.items()},
        "comparisons": comparisons,
    }


def main() -> int:
    payload = {"configs": {}}
    for cfg in CONFIGS:
        print(f"[run] {cfg['name']} reps={cfg['reps']} ...", flush=True)
        payload["configs"][cfg["name"]] = _run_config(cfg)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "operator_consistency.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
