"""Reference NumPy migration utilities for the hex chasing scripts.

This module contains the CPU CSR reference used as the golden distribution by
the operator-level comparisons, together with the hex Gaussian kernel and the
continuous sampling helpers.  It is NumPy-only and does not import natal.

The functions were extracted from the retired ``compare_migration_models.py``;
the M0/M1 approximation models are not part of this module.
"""

from __future__ import annotations

import numpy as np

CSR = tuple[np.ndarray, np.ndarray, np.ndarray]


def hex_gaussian(size: int, mean_dispersal: float) -> np.ndarray:
    """Return a normalized hex-metric Gaussian kernel (centre kept)."""
    radius = size // 2
    dr, dc = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    sigma = mean_dispersal / np.sqrt(np.pi / 2.0)
    kernel = np.exp(-0.5 * (dr**2 + dc**2 + dr * dc) / sigma**2)
    return kernel / kernel.sum()


def build_csr(rows: int, cols: int, kernel: np.ndarray) -> CSR:
    """Fold the kernel into drop-and-renormalize CSR (row sums equal 1)."""
    k = kernel.shape[0]
    radius = k // 2
    off = kernel.copy()
    off[radius, radius] = 0.0
    indptr = [0]
    dest: list[int] = []
    weights: list[float] = []
    for src in range(rows * cols):
        r, c = divmod(src, cols)
        row_dest: list[int] = []
        row_w: list[float] = []
        for kr in range(k):
            for kc in range(k):
                w = float(off[kr, kc])
                if w <= 0.0:
                    continue
                rr, cc = r + kr - radius, c + kc - radius
                if 0 <= rr < rows and 0 <= cc < cols:
                    row_dest.append(rr * cols + cc)
                    row_w.append(w)
        wsum = sum(row_w)
        weights.extend([w / wsum for w in row_w])
        dest.extend(row_dest)
        indptr.append(len(dest))
    return (
        np.asarray(indptr, dtype=np.int64),
        np.asarray(dest, dtype=np.int64),
        np.asarray(weights, dtype=np.float64),
    )


def continuous_binomial(rng: np.random.Generator, n: float, p: float) -> float:
    """natal ``continuous_binomial``: Beta proportion times ``n``."""
    if p <= 0.0 or n <= 0.0:
        return 0.0
    if p >= 1.0:
        return n
    if n <= 1.0:
        return n * p
    conc = n - 1.0
    ga = rng.gamma(shape=max(p * conc, 1e-12))
    gb = rng.gamma(shape=max((1.0 - p) * conc, 1e-12))
    return n * ga / (ga + gb)


def continuous_multinomial(
    rng: np.random.Generator, n: float, probs: np.ndarray
) -> np.ndarray:
    """natal ``continuous_multinomial``: Gamma draws normalized to sum ``n``."""
    if n <= 0.0:
        return np.zeros_like(probs)
    if n <= 1.0:
        return n * probs
    alpha = probs * (n - 1.0)
    draws = np.where(alpha > 0.0, rng.gamma(shape=np.maximum(alpha, 1e-12)), 0.0)
    total = draws.sum()
    if total <= 0.0:
        return n * probs
    return n * draws / total


def cpu_stochastic(
    field: np.ndarray, csr: CSR, rate: float, rng: np.random.Generator
) -> np.ndarray:
    """Continuous CSR stochastic migration (binomial outbound + Dirichlet row)."""
    indptr, dest, weights = csr
    out = field.astype(np.float64).copy()
    for src in range(field.shape[0]):
        n = field[src]
        if n <= 0.0:
            continue
        outbound = continuous_binomial(rng, n, rate)
        out[src] -= outbound
        if outbound <= 0.0:
            continue
        lo, hi = indptr[src], indptr[src + 1]
        probs = weights[lo:hi]
        probs = probs / probs.sum()
        out[dest[lo:hi]] += continuous_multinomial(rng, outbound, probs)
    return out


def lag_covariance(
    values: np.ndarray, rows: int, cols: int, lags: list[tuple[int, int]]
) -> dict[tuple[int, int], float]:
    """Lag-averaged spatial covariance (averages over replicate and grid pairs).

    Averaging over translation-equivalent pairs reduces the Monte Carlo noise
    that dominates a raw full-covariance comparison at a few hundred replicates.
    """
    field = values.reshape(values.shape[0], rows, cols)
    mean = field.mean(axis=0)
    out: dict[tuple[int, int], float] = {}
    for dr, dc in lags:
        r0, r1 = max(0, -dr), min(rows, rows - dr)
        c0, c1 = max(0, -dc), min(cols, cols - dc)
        a = field[:, r0:r1, c0:c1]
        b = field[:, r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        ma = mean[r0:r1, c0:c1]
        mb = mean[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        out[(dr, dc)] = float(((a - ma) * (b - mb)).mean())
    return out
