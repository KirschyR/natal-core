"""Operator-level consistency runner for selected spatial backends.

By default this compares CPU CSR, CuPy ``gpu_stencil``, and Rust
``rust_stencil`` against the CPU CSR reference.  ``--strategies``/``--reference``
allow a two-backend comparison (for example GPU-only large-ground runs).
"""

from __future__ import annotations

import argparse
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
DEFAULT_STRATEGIES = ("cpu", "gpu_stencil", "rust_stencil")


def _sample_backend(
    method: str,
    field: np.ndarray,
    kernel: np.ndarray,
    csr: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    cupy: CuPyStencilMigrator | None,
    rust: GpuStencilMigrator | None,
    seeds: list[int],
) -> tuple[np.ndarray, float]:
    samples = np.empty((len(seeds), field.size), dtype=np.float64)
    elapsed = 0.0
    for index, rep_seed in enumerate(seeds):
        t0 = time.perf_counter()
        if method == "cpu":
            if csr is None:
                raise ValueError("CPU CSR reference requires the CPU strategy")
            rng = np.random.default_rng(rep_seed)
            samples[index] = reference.cpu_stochastic(field.ravel(), csr, 0.5, rng)
        elif method == "gpu_stencil":
            if cupy is None:
                raise ValueError("gpu_stencil migrator was not created")
            samples[index] = cupy.migrate(field[None, :], 0.5, rep_seed, 0)[0]
        elif method == "rust_stencil":
            if rust is None:
                raise ValueError("rust_stencil migrator was not created")
            samples[index] = rust.migrate(field[None, :], 0.5, rep_seed, 0)[0]
        else:
            raise ValueError(f"unsupported operator backend: {method}")
        elapsed += time.perf_counter() - t0
    return samples, elapsed / len(seeds)


def _run_config(
    cfg: dict,
    methods: tuple[str, ...],
    reference_method: str,
    seed: int = 0,
    low: int = 5,
    high: int = 26,
) -> dict:
    if reference_method not in methods:
        raise ValueError("reference must be one of the selected strategies")
    rows = cols = int(cfg["arena"])
    reps = int(cfg["reps"])
    kernel = reference.hex_gaussian(int(cfg["kernel_size"]), float(cfg["avd"]))
    field = np.random.default_rng(seed).integers(low, high, size=(rows, cols)).astype(np.float64)
    csr = reference.build_csr(rows, cols, kernel) if "cpu" in methods else None
    cupy = CuPyStencilMigrator(rows, cols, 1, kernel) if "gpu_stencil" in methods else None
    rust = GpuStencilMigrator(rows, cols, 1, kernel) if "rust_stencil" in methods else None
    seeds = [seed + 1 + rep for rep in range(reps)]
    samples: dict[str, np.ndarray] = {}
    timing: dict[str, float] = {}
    for method in methods:
        samples[method], timing[method] = _sample_backend(
            method, field, kernel, csr, cupy, rust, seeds
        )
    initial_total = float(field.sum())
    comparisons = {
        method: metrics.operator_summary(
            samples[reference_method],
            samples[method],
            rows,
            cols,
            initial_total=initial_total,
            seed=seed + 1 + index,
        )
        for index, method in enumerate(methods)
        if method != reference_method
    }
    repeat_identical = None
    if cupy is not None:
        first = cupy.migrate(field[None, :], 0.5, seed + 999, 0)
        second = cupy.migrate(field[None, :], 0.5, seed + 999, 0)
        repeat_identical = bool(np.array_equal(first, second))
    return {
        "config": cfg,
        "seed": seed,
        "initial_total": initial_total,
        "rate": 0.5,
        "methods": list(methods),
        "reference": reference_method,
        "reference_description": (
            "NumPy mirror of natal continuous CSR"
            if reference_method == "cpu"
            else reference_method
        ),
        "repeat_identical_gpu_stencil": repeat_identical,
        "timing_per_rep_seconds": timing,
        "comparisons": comparisons,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", default="small,large")
    parser.add_argument(
        "--strategies",
        default=",".join(DEFAULT_STRATEGIES),
        help="comma-separated backends; subset of cpu,gpu_stencil,rust_stencil",
    )
    parser.add_argument("--reference", default="cpu")
    parser.add_argument("--reps", type=int, default=0)
    parser.add_argument("--arena", type=int, default=0)
    parser.add_argument("--kernel-size", type=int, default=0)
    parser.add_argument("--avd", type=float, default=0.0)
    parser.add_argument(
        "--name", default="", help="rename the output config (e.g. large_ground)"
    )
    parser.add_argument("--out", type=Path, default=RESULTS / "operator_consistency.json")
    args = parser.parse_args()
    methods = tuple(part.strip() for part in args.strategies.split(",") if part.strip())
    if not methods:
        raise SystemExit("at least one strategy is required")
    wanted = set(args.configs.split(","))
    payload = {"methods": list(methods), "reference": args.reference, "configs": {}}
    for original in CONFIGS:
        if original["name"] not in wanted:
            continue
        cfg = dict(original)
        if args.reps > 0:
            cfg["reps"] = args.reps
        if args.arena > 0:
            cfg["arena"] = args.arena
        if args.kernel_size > 0:
            cfg["kernel_size"] = args.kernel_size
        if args.avd > 0.0:
            cfg["avd"] = args.avd
        if args.name:
            cfg["name"] = args.name
        print(f"[run] {cfg['name']} reps={cfg['reps']} strategies={methods} ...", flush=True)
        payload["configs"][cfg["name"]] = _run_config(cfg, methods, args.reference)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
