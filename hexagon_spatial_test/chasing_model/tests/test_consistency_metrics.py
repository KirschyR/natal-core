"""Synthetic-data tests for the two-sample consistency metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import consistency_metrics as cm  # noqa: E402


def _samples(seed: int = 0, n: int = 120, q: int = 4) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, q)), rng.normal(size=(n, q))


def test_same_distribution_is_not_detected() -> None:
    a, b = _samples(seed=3)
    energy, p_energy = cm.permutation_test(a, b, cm.energy_distance, n_perm=199, seed=1)
    sigma = cm.rbf_bandwidth(a, b)
    mmd, p_mmd = cm.permutation_test(
        a, b, lambda x, y: cm.mmd2_rbf(x, y, sigma=sigma), n_perm=199, seed=2
    )
    assert abs(energy) < 0.1
    assert abs(mmd) < 0.05
    assert p_energy > 0.01
    assert p_mmd > 0.01


def test_mean_shift_is_detected() -> None:
    a, b = _samples(seed=4)
    shifted = b + 3.0
    _, p_energy = cm.permutation_test(a, shifted, cm.energy_distance, n_perm=199, seed=3)
    sigma = cm.rbf_bandwidth(a, shifted)
    _, p_mmd = cm.permutation_test(
        a, shifted, lambda x, y: cm.mmd2_rbf(x, y, sigma=sigma), n_perm=199, seed=4
    )
    assert p_energy < 0.01
    assert p_mmd < 0.01


def test_variance_shift_is_detected() -> None:
    a, b = _samples(seed=5)
    inflated = b * 3.0
    _, p_energy = cm.permutation_test(a, inflated, cm.energy_distance, n_perm=199, seed=5)
    assert p_energy < 0.01


def test_robust_standardize_drops_constants() -> None:
    features = {
        "a": np.array([[1.0, 2.0, 0.0], [1.0, 3.0, 0.0], [1.0, 4.0, 0.0]]),
        "b": np.array([[1.0, 2.5, 0.0], [1.0, 3.5, 0.0], [1.0, 4.5, 0.0]]),
    }
    standardized, info = cm.robust_standardize(features)
    assert info["n_kept_features"] == 1
    assert standardized["a"].shape == (3, 1)
    stacked_mean = np.vstack([standardized["a"], standardized["b"]]).mean()
    assert abs(stacked_mean) < 1e-12


def test_self_split_returns_distribution() -> None:
    a, _ = _samples(seed=6)
    result = cm.self_split(a, cm.energy_distance, n_splits=5, seed=7)
    assert result is not None
    assert abs(result["mean"]) < 0.1
    assert result["p05"] <= result["p95"]
    assert len(result["values"]) == 5


def test_operator_summary_invariants() -> None:
    rng = np.random.default_rng(8)
    cpu = rng.uniform(10.0, 20.0, size=(40, 9))
    candidate = cpu + rng.normal(scale=1e-3, size=cpu.shape)
    summary = cm.operator_summary(cpu, candidate, rows=3, cols=3, initial_total=float(cpu[0].sum()))
    assert summary["mean_abs_rel_max"] < 1e-3
    assert 0.0 <= summary["variance_ratio_median"]
    assert summary["negative_fraction_candidate"] == 0.0
    assert summary["lag_abs_max"] >= 0.0

def test_unbiased_u_statistics_have_zero_mean_under_null() -> None:
    """Unequal/equal sample sizes must share the same zero-mean baseline."""
    tolerances = {"energy": 0.02, "mmd": 0.005}
    for n, m in ((25, 50), (25, 25), (50, 50)):
        rng = np.random.default_rng(100 + n + m)
        energies = []
        mmds = []
        for _ in range(200):
            a = rng.normal(size=(n, 3))
            b = rng.normal(size=(m, 3))
            energies.append(cm.energy_distance(a, b))
            mmds.append(cm.mmd2_rbf(a, b))
        energy_mean = float(np.mean(energies))
        mmd_mean = float(np.mean(mmds))
        assert abs(energy_mean) < tolerances["energy"], (n, m, energy_mean)
        assert abs(mmd_mean) < tolerances["mmd"], (n, m, mmd_mean)
