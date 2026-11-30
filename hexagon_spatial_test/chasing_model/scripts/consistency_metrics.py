"""Two-sample consistency metrics for the chasing migration backends.

The module implements the evaluation scheme in ``RandomnessRealization.md``
Appendix F: operator-level moment/lag-covariance summaries plus full-model
Energy Distance and RBF-MMD² with permutation tests and self-split controls.
No classifier training is involved.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.spatial.distance import cdist

LAGS = [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (2, 0)]
MIN_FULL_MODEL_REPS = 30


def lag_covariance(
    samples: np.ndarray, rows: int, cols: int, lags: list[tuple[int, int]]
) -> dict[tuple[int, int], float]:
    """Return lag-averaged spatial covariance for replicate fields."""
    field = samples.reshape(samples.shape[0], rows, cols)
    mean = field.mean(axis=0)
    result: dict[tuple[int, int], float] = {}
    for dr, dc in lags:
        r0, r1 = max(0, -dr), min(rows, rows - dr)
        c0, c1 = max(0, -dc), min(cols, cols - dc)
        a = field[:, r0:r1, c0:c1]
        b = field[:, r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        ma = mean[r0:r1, c0:c1]
        mb = mean[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        result[(dr, dc)] = float(((a - ma) * (b - mb)).mean())
    return result


def energy_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Return the unbiased empirical Energy Distance (U-statistic).

    Within-sample distance sums exclude the diagonal, so the estimator has
    expectation zero under the null ``P_A = P_B``.  Finite samples may give a
    small negative value.
    """
    n = len(a)
    m = len(b)
    if n < 2 or m < 2:
        raise ValueError("Energy Distance needs at least two samples per group")
    cross = float(cdist(a, b).mean())
    aa = float(cdist(a, a).sum() / (n * (n - 1)))
    bb = float(cdist(b, b).sum() / (m * (m - 1)))
    return 2.0 * cross - aa - bb


def rbf_bandwidth(a: np.ndarray, b: np.ndarray) -> float:
    """Median pairwise-distance heuristic on the pooled sample."""
    pooled = np.vstack([a, b])
    distances = cdist(pooled, pooled)
    upper = distances[np.triu_indices(len(pooled), k=1)]
    positive = upper[upper > 0.0]
    if positive.size == 0:
        return 1.0
    value = float(np.median(positive))
    return value if value > 0.0 else 1.0


def mmd2_rbf(a: np.ndarray, b: np.ndarray, sigma: float | None = None) -> float:
    """Return the unbiased RBF-MMD² (U-statistic).

    Within-sample kernel sums exclude the diagonal, so the estimator has
    expectation zero under the null ``P_A = P_B``.  Finite samples may give a
    small negative value.
    """
    n = len(a)
    m = len(b)
    if n < 2 or m < 2:
        raise ValueError("MMD² needs at least two samples per group")
    if sigma is None:
        sigma = rbf_bandwidth(a, b)
    inv = 1.0 / (2.0 * sigma * sigma)
    kaa_matrix = np.exp(-inv * cdist(a, a) ** 2)
    kbb_matrix = np.exp(-inv * cdist(b, b) ** 2)
    kaa = float((kaa_matrix.sum() - np.trace(kaa_matrix)) / (n * (n - 1)))
    kbb = float((kbb_matrix.sum() - np.trace(kbb_matrix)) / (m * (m - 1)))
    kab = float(np.exp(-inv * cdist(a, b) ** 2).mean())
    return kaa + kbb - 2.0 * kab


def permutation_test(
    a: np.ndarray,
    b: np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray], float],
    n_perm: int = 999,
    seed: int = 0,
) -> tuple[float, float]:
    """Return ``(observed, p_right_tail)`` for a two-sample statistic."""
    observed = float(statistic(a, b))
    pooled = np.vstack([a, b])
    n_a = len(a)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm, dtype=np.float64)
    for index in range(n_perm):
        order = rng.permutation(len(pooled))
        null[index] = statistic(pooled[order[:n_a]], pooled[order[n_a:]])
    p_value = (1.0 + float(np.sum(null >= observed))) / (n_perm + 1.0)
    return observed, p_value


def self_split(
    x: np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray], float],
    n_splits: int = 20,
    seed: int = 0,
) -> dict[str, float | list[float]] | None:
    """Return within-method split distances as a negative-control baseline."""
    if len(x) < 4:
        return None
    rng = np.random.default_rng(seed)
    values: list[float] = []
    half = len(x) // 2
    for _ in range(n_splits):
        order = rng.permutation(len(x))
        values.append(float(statistic(x[order[:half]], x[order[half : 2 * half]])))
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "p05": float(np.percentile(array, 5)),
        "p95": float(np.percentile(array, 95)),
        "values": values,
    }


def robust_standardize(
    features: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Clean near-constant columns and standardize with a pooled mean/std."""
    methods = list(features)
    stacked = np.vstack([features[method] for method in methods])
    mean = stacked.mean(axis=0)
    std = stacked.std(axis=0, ddof=1)
    floor = np.maximum(1e-8, 1e-6 * np.maximum(np.abs(mean), 1.0))
    keep = std > floor
    if not np.any(keep):
        raise ValueError("all features are zero-variance/near-constant")
    standardized = {
        method: (features[method][:, keep] - mean[keep]) / np.maximum(std[keep], floor[keep])
        for method in methods
    }
    info = {
        "n_input_features": int(stacked.shape[1]),
        "n_kept_features": int(keep.sum()),
        "kept_indices": np.flatnonzero(keep).tolist(),
        "dropped_indices": np.flatnonzero(~keep).tolist(),
    }
    return standardized, info


def build_model_features(
    series: dict[str, np.ndarray],
    methods: tuple[str, ...],
    ticks: list[int],
    total_ticks: int,
) -> dict[str, np.ndarray]:
    """Build the stable full-model feature matrix for each strategy."""
    features: dict[str, np.ndarray] = {}
    for method in methods:
        drive = np.asarray(series[f"{method}_drive"], dtype=np.float64)
        total = np.asarray(series[f"{method}_total"], dtype=np.float64)
        front = np.asarray(series[f"{method}_front"], dtype=np.float64)
        selected = drive.mean(axis=2)
        hit = selected >= 0.5
        t50 = np.where(hit.any(axis=1), np.argmax(hit, axis=1), total_ticks)
        features[method] = np.concatenate(
            [
                drive[:, ticks, :].reshape(len(drive), -1),
                total[:, ticks],
                front[:, ticks],
                np.asarray(t50, dtype=np.float64)[:, None],
            ],
            axis=1,
        )
    return features


def full_model_consistency(
    series: dict[str, np.ndarray],
    methods: tuple[str, ...],
    ticks: list[int],
    total_ticks: int,
    n_perm: int = 999,
    n_splits: int = 20,
    seed: int = 0,
    min_reps: int = MIN_FULL_MODEL_REPS,
) -> dict[str, object]:
    """Compute Energy Distance/MMD² pairwise tests and self-split baselines."""
    reps = {method: int(np.asarray(series[f"{method}_drive"]).shape[0]) for method in methods}
    if any(value < min_reps for value in reps.values()):
        return {
            "skipped": True,
            "reason": f"至少一个策略的 R 小于 {min_reps}",
            "reps": reps,
        }
    raw_features = build_model_features(series, methods, ticks, total_ticks)
    standardized, feature_info = robust_standardize(raw_features)
    sigma = rbf_bandwidth(
        np.vstack([standardized[method] for method in methods]),
        np.vstack([standardized[method] for method in methods]),
    )
    mmd_stat = lambda x, y: mmd2_rbf(x, y, sigma=sigma)  # noqa: E731
    pairs: list[dict[str, object]] = []
    for i, first in enumerate(methods):
        for second in methods[i + 1 :]:
            energy_obs, energy_p = permutation_test(
                standardized[first], standardized[second], energy_distance, n_perm, seed
            )
            mmd_obs, mmd_p = permutation_test(
                standardized[first], standardized[second], mmd_stat, n_perm, seed + 1
            )
            pairs.append(
                {
                    "a": first,
                    "b": second,
                    "energy": {"observed": energy_obs, "p": energy_p},
                    "mmd": {"observed": mmd_obs, "p": mmd_p},
                }
            )
    self_split_result: dict[str, object] = {}
    for index, method in enumerate(methods):
        self_split_result[method] = {
            "energy": self_split(standardized[method], energy_distance, n_splits, seed + 10 + index),
            "mmd": self_split(standardized[method], mmd_stat, n_splits, seed + 20 + index),
        }
    return {
        "skipped": False,
        "reps": reps,
        "features": feature_info,
        "rbf_sigma": sigma,
        "pairs": pairs,
        "self_split": self_split_result,
    }


def operator_summary(
    cpu_samples: np.ndarray,
    candidate_samples: np.ndarray,
    rows: int,
    cols: int,
    initial_total: float | None = None,
    bootstrap: int = 200,
    seed: int = 0,
) -> dict[str, object]:
    """Summarize one candidate backend against the CPU CSR operator."""
    reps = cpu_samples.shape[0]
    cpu_mean = cpu_samples.mean(axis=0)
    candidate_mean = candidate_samples.mean(axis=0)
    cpu_var = cpu_samples.var(axis=0, ddof=1)
    candidate_var = candidate_samples.var(axis=0, ddof=1)
    diff = candidate_mean - cpu_mean
    se = np.sqrt(cpu_var / reps + candidate_var / reps)
    relative = np.abs(diff) / np.maximum(np.abs(cpu_mean), 1e-9)
    ratio = np.divide(candidate_var, cpu_var, out=np.ones_like(candidate_var), where=cpu_var > 0.0)
    rng = np.random.default_rng(seed)
    boot_ratio = np.empty(bootstrap)
    for index in range(bootstrap):
        cpu_idx = rng.integers(0, reps, reps)
        candidate_idx = rng.integers(0, reps, reps)
        boot_cpu = cpu_samples[cpu_idx].var(axis=0, ddof=1)
        boot_candidate = candidate_samples[candidate_idx].var(axis=0, ddof=1)
        boot_ratio[index] = np.median(
            np.divide(boot_candidate, boot_cpu, out=np.ones_like(boot_candidate), where=boot_cpu > 0.0)
        )
    cpu_lag = lag_covariance(cpu_samples, rows, cols, LAGS)
    candidate_lag = lag_covariance(candidate_samples, rows, cols, LAGS)
    lag_diff = {lag: candidate_lag[lag] - cpu_lag[lag] for lag in LAGS}
    lag_abs = np.asarray([abs(value) for value in lag_diff.values()])
    total_cpu = cpu_samples.sum(axis=1)
    total_candidate = candidate_samples.sum(axis=1)
    return {
        "reps": reps,
        "mean_abs_rel_median": float(np.median(relative)),
        "mean_abs_rel_max": float(np.max(relative)),
        "mean_outside_3se_fraction": float((np.abs(diff) > 3.0 * np.maximum(se, 1e-12)).mean()),
        "variance_ratio_median": float(np.median(ratio)),
        "variance_ratio_p05": float(np.percentile(ratio, 5)),
        "variance_ratio_p95": float(np.percentile(ratio, 95)),
        "variance_ratio_median_ci95": [
            float(np.percentile(boot_ratio, 2.5)),
            float(np.percentile(boot_ratio, 97.5)),
        ],
        "mc_ratio_reference": float(np.sqrt(2.0 / max(reps - 1, 1))),
        "lag_covariance": {
            f"{dr},{dc}": {
                "cpu": cpu_lag[(dr, dc)],
                "candidate": candidate_lag[(dr, dc)],
                "diff": lag_diff[(dr, dc)],
            }
            for dr, dc in LAGS
        },
        "lag_abs_max": float(lag_abs.max()),
        "lag_abs_mean": float(lag_abs.mean()),
        "total_mean_cpu": float(total_cpu.mean()),
        "total_std_cpu": float(total_cpu.std(ddof=1)),
        "total_mean_candidate": float(total_candidate.mean()),
        "total_std_candidate": float(total_candidate.std(ddof=1)),
        "conservation_abs_error": (
            None if initial_total is None else float(abs(total_candidate.mean() - initial_total))
        ),
        "negative_fraction_cpu": float((cpu_samples < 0.0).mean()),
        "negative_fraction_candidate": float((candidate_samples < 0.0).mean()),
    }
