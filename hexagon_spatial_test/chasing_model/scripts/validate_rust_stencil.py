"""Operator-level validation of the Rust CUDA stencil against CPU/torch.

Run with the conda Python (torch + CUDA) and the Rust cdylib built:

    export LD_LIBRARY_PATH="/opt/conda/lib:/opt/conda/lib/python3.11/site-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH"
    /opt/conda/bin/python hexagon_spatial_test/chasing_model/scripts/validate_rust_stencil.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import compare_migration_models as reference
import direct_stencil_migration as cpu_stencil
import direct_stencil_migration_torch as torch_stencil
import gpu_stencil_rs
import numpy as np
import torch
from direct_stencil_operator import _summary

HERE = Path(__file__).resolve().parent.parent
RESULTS = HERE / "results"

CONFIGS = [
    {"name": "small", "arena": 15, "kernel_size": 7, "avd": 0.8, "reps": 100},
    {"name": "large", "arena": 31, "kernel_size": 11, "avd": 1.5, "reps": 50},
]


def _run_config(cfg: dict, seed: int, low: int, high: int) -> dict:
    rows = cols = int(cfg["arena"])
    reps = int(cfg["reps"])
    kernel = reference.hex_gaussian(int(cfg["kernel_size"]), float(cfg["avd"]))
    field = np.random.default_rng(seed).integers(low, high, size=(rows, cols)).astype(np.float64)
    n = rows * cols
    rust = gpu_stencil_rs.GpuStencilMigrator(rows, cols, 1, kernel)
    cpu_samples = np.empty((reps, n), dtype=np.float64)
    torch_samples = np.empty((reps, n), dtype=np.float64)
    rust_samples = np.empty((reps, n), dtype=np.float64)
    device = torch.device("cuda")
    times = {"cpu": 0.0, "torch": 0.0, "rust": 0.0}
    rust_total_error = np.empty(reps)

    for rep in range(reps):
        rep_seed = seed + 1 + rep
        t0 = time.perf_counter()
        cpu_out, _ = cpu_stencil.stencil_migrate_field(
            field.ravel(), rows, cols, kernel, 0.5, rep_seed
        )
        times["cpu"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        fields = torch.as_tensor(field.reshape(1, n), dtype=torch.float32, device=device)
        torch_out, _ = torch_stencil.stencil_migrate_planes_torch(
            fields, rows, cols, kernel, 0.5, rep_seed, 0, dtype=torch.float32
        )
        torch_samples[rep] = torch_out[0].cpu().numpy().astype(np.float64)
        times["torch"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        rust_out = rust.migrate(field.reshape(1, n), 0.5, rep_seed, 0)[0]
        times["rust"] += time.perf_counter() - t0
        rust_samples[rep] = rust_out.astype(np.float64)
        cpu_samples[rep] = cpu_out
        rust_total_error[rep] = float(abs(rust_out.sum() - field.sum()))

    repeat_a = rust.migrate(field.reshape(1, n), 0.5, seed + 12345, 0)
    repeat_b = rust.migrate(field.reshape(1, n), 0.5, seed + 12345, 0)
    repeat_identical = bool(np.array_equal(repeat_a, repeat_b))

    return {
        "config": cfg,
        "seed": seed,
        "initial_total": float(field.sum()),
        "rust_repeat_identical": repeat_identical,
        "rust_total_error_max": float(rust_total_error.max()),
        "rust_conservation_max": float(rust_total_error.max()),
        "rust_vs_cpu": _summary(cpu_samples, rust_samples, rows, cols, seed),
        "torch_vs_cpu": _summary(cpu_samples, torch_samples, rows, cols, seed),
        "rust_vs_torch": _summary(torch_samples, rust_samples, rows, cols, seed),
        "timing_per_rep_seconds": {key: value / reps for key, value in times.items()},
    }


def main() -> int:
    payload = {"configs": {}}
    for cfg in CONFIGS:
        print(f"[run] {cfg['name']} reps={cfg['reps']} ...", flush=True)
        payload["configs"][cfg["name"]] = _run_config(cfg, seed=0, low=5, high=26)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "rust_gpu_stencil_validation.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
