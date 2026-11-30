"""Behavior tests for the extracted migration reference and model core."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import migration_reference as reference  # noqa: E402
import model_core as core  # noqa: E402


def test_hex_kernel_and_csr_are_normalized() -> None:
    kernel = reference.hex_gaussian(size=7, mean_dispersal=1.0)
    assert np.isclose(kernel.sum(), 1.0)
    indptr, dest, weights = reference.build_csr(9, 9, kernel)
    assert indptr[0] == 0
    assert indptr[-1] == dest.size == weights.size
    for src in range(9 * 9):
        row = weights[indptr[src] : indptr[src + 1]]
        assert np.isclose(row.sum(), 1.0)
        assert src not in dest[indptr[src] : indptr[src + 1]]


def test_cpu_stochastic_conserves_total_and_is_nonnegative() -> None:
    kernel = reference.hex_gaussian(size=7, mean_dispersal=1.0)
    csr = reference.build_csr(7, 7, kernel)
    field = np.random.default_rng(0).integers(1, 8, size=7 * 7).astype(float)
    out = reference.cpu_stochastic(
        field, csr, rate=0.5, rng=np.random.default_rng(1)
    )
    assert np.all(out >= 0.0)
    assert np.isclose(out.sum(), field.sum(), rtol=1e-12, atol=1e-12)


def test_lag_covariance_keys_and_diagonal() -> None:
    values = np.random.default_rng(2).normal(size=(20, 5 * 5))
    lags = [(0, 0), (0, 1), (1, 0)]
    result = reference.lag_covariance(values, 5, 5, lags)
    assert set(result) == set(lags)
    per_deme_var = values.reshape(values.shape[0], 5, 5).var(axis=0, ddof=0)
    assert np.isclose(result[(0, 0)], per_deme_var.mean(), rtol=1e-12)


def test_lifecycle_and_migration_smoke() -> None:
    data = core.initial_state(7, 7, radius=2.0, release_multiple=0.5, scale=10.0)
    assert data.shape == (core.Z, core.S, core.A, 7, 7)
    assert np.all(data >= 0.0)

    tensor = np.full((core.Z, core.Z, core.Z), 1.0 / core.Z)
    rng = np.random.default_rng(3)
    newborns = core.reproduction(data, tensor, rng)
    core.event_r(data, newborns, rng)
    core.event_s(data, core.DENSITY_REF * 10.0, rng)
    core.event_a(data)
    assert np.all(data >= 0.0)
    assert np.all(np.isfinite(data))

    kernel = reference.hex_gaussian(size=5, mean_dispersal=1.0)
    csr = reference.build_csr(7, 7, kernel)
    before = data[:, :, core.NEW_ADULT_AGE :].sum()
    core.cpu_migrate(data, csr, rate=0.5, rng=rng)
    after = data[:, :, core.NEW_ADULT_AGE :].sum()
    assert np.isclose(after, before, rtol=1e-12, atol=1e-12)
    assert np.all(data >= 0.0)

    selected = core.select_demes(7, 7)
    record = core.record(data, selected)
    assert set(record) == {
        "drive",
        "non_egg",
        "juvenile",
        "coverage",
        "front",
        "total",
        "drive_field",
    }
    assert len(selected) == len(record["drive"])
    assert np.isfinite(record["total"])
