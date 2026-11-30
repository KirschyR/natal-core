"""Three-type RSA hex lifecycle shared by the chasing scripts.

The module holds the age-structured R-S-A lifecycle, continuous samplers, the
homing offspring tensor cache, the NumPy CPU CSR migration backend, and the
per-tick record used by the demos and future chasing experiments.  It is
NumPy-only; plotting lives in ``hex_plotting`` and reference migration
utilities in ``migration_reference``.

The numerical model was extracted from the retired
``compare_strategies_v3.py`` without changing its semantics.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
RESULTS = HERE / "results"

F = 8
M = 5
Z = 3  # WT|WT, WT|Drive, Drive|Drive
S = 2
A = 10
NEW_ADULT_AGE = 2
EGGS = 40.0
LAMBDA = 5.0
SF = (F + 1) / 2.0
SEX_RATIO = 0.5
DENSITY_REF = EGGS + 5.0 * (4.0 / (F + 1))
PURE_W = 0
DRIVE = 2
CARRIER = (1, 2)
RELEASE_RADIUS = 3.0
RELEASE_MULTIPLE = 0.5
MIGRATION_RATE = 1.0
VIABILITY_DD = 1.0
FECUNDITY_DD = 1.0
EPS = 1e-12
COVERS = (0.1, 0.5, 0.9)

_FEMALE_AGING = [1.0 - 1.0 / (F - i + 1) for i in range(1, F)]
_MALE_AGING = [1.0 - 1.0 / (M - i + 1) for i in range(1, M)]
SURVIVAL = np.array(
    [
        [1.0, 1.0, *_FEMALE_AGING, 0.0],
        [1.0, 1.0, *_MALE_AGING] + [0.0] * (A - 2 - len(_MALE_AGING)),
    ]
)


def homing_tensor(dc: float = 0.8) -> np.ndarray:
    """Return natal's ``(Z, Z, Z)`` homing offspring tensor for [WT, Drive]."""
    cache = RESULTS / f"homing_tensor_3type_dc{dc:g}.npy"
    try:
        import natal as nt
    except ModuleNotFoundError:
        if cache.exists():
            return np.load(cache)
        raise ModuleNotFoundError(
            f"natal is unavailable and cached tensor {cache} is missing; "
            "run with the natal virtualenv to generate it"
        ) from None
    species = nt.Species.from_dict(
        "ChasingStrategies", {"chr1": {"loc": ["WT", "Drive"]}}
    )
    drive = nt.HomingDrive(
        name="ChasingHoming",
        drive_allele="Drive",
        target_allele="WT",
        cas9_allele="Drive",
        drive_conversion_rate=dc,
        late_germline_resistance_formation_rate=0.0,
        embryo_resistance_formation_rate=0.0,
        functional_resistance_ratio=0.0,
        fecundity_scaling=1.0,
        viability_scaling=1.0,
    )
    pop = (
        nt.DiscreteGenerationPopulation.setup(species, stochastic=False)
        .setup(name="chasing_tensor")
        .initial_state({"female": {"WT|WT": 10.0}, "male": {"WT|WT": 10.0}})
        .presets(drive)
        .build()
    )
    return np.asarray(pop.config.offspring_tensor, dtype=np.float64)


def age_vector() -> np.ndarray:
    ages_m = (1.0 / SF) * np.array([1.0 - i / M for i in range(M)])
    ages_f = (1.0 / SF) * np.array([1.0 - i / F for i in range(F)])
    return np.concatenate([[EGGS, 4.0 / (F + 1)], ages_m, ages_f])


def initial_state(
    rows: int, cols: int, radius: float, release_multiple: float, scale: float = 1.0
) -> np.ndarray:
    """Uniform WT (age0=0) plus male homozygous-drive release in a central disc."""
    ages = age_vector()
    base_f = np.zeros(A)
    base_m = np.zeros(A)
    base_f[1] = ages[1] * 0.5
    base_m[1] = ages[1] * 0.5
    base_f[NEW_ADULT_AGE:] = ages[2 + M :]
    base_m[NEW_ADULT_AGE : NEW_ADULT_AGE + M] = ages[2 : 2 + M]

    data = np.zeros((Z, S, A, rows, cols))
    data[PURE_W, 0] = base_f[:, None, None]
    data[PURE_W, 1] = base_m[:, None, None]
    rr, cc = np.mgrid[0:rows, 0:cols]
    mask = (rr - (rows - 1) / 2.0) ** 2 + (cc - (cols - 1) / 2.0) ** 2 <= radius**2
    data[DRIVE, 1, NEW_ADULT_AGE, mask] += release_multiple * base_m[NEW_ADULT_AGE]
    return data * scale


def _v_poisson(rng: np.random.Generator, lam: np.ndarray) -> np.ndarray:
    lam = np.asarray(lam, dtype=float)
    out = np.zeros_like(lam)
    mask = lam > EPS
    if mask.any():
        out[mask] = rng.gamma(shape=lam[mask], scale=1.0)
    return out


def _v_binomial(rng: np.random.Generator, n: np.ndarray, p: np.ndarray) -> np.ndarray:
    n, p = (np.asarray(a, dtype=float) for a in np.broadcast_arrays(n, p))
    out = np.zeros(n.shape)
    large_p = p >= 1.0 - EPS
    out[large_p] = n[large_p]
    middle = (p > EPS) & ~large_p
    small_n = middle & (n <= 1.0 + EPS)
    out[small_n] = n[small_n] * p[small_n]
    big_n = middle & (n > 1.0 + EPS)
    if big_n.any():
        conc = n[big_n] - 1.0
        alpha = np.maximum(p[big_n] * conc, EPS)
        beta = np.maximum((1.0 - p[big_n]) * conc, EPS)
        num = rng.gamma(shape=alpha, scale=1.0)
        den = rng.gamma(shape=beta, scale=1.0)
        denom = num + den
        prop = np.full_like(num, 0.5)
        np.divide(num, denom, out=prop, where=denom > EPS)
        prop = np.where(denom > EPS, prop, p[big_n])
        out[big_n] = prop * n[big_n]
    return out


def _v_multinomial(
    rng: np.random.Generator, nvec: np.ndarray, probs: np.ndarray
) -> np.ndarray:
    probs = np.asarray(probs, dtype=float)
    n = np.asarray(nvec, dtype=float)[None, :]
    out = n * probs
    big = (n > 1.0 + EPS).ravel()
    if big.any():
        nb = n[:, big]
        pb = probs[:, big]
        alpha = np.maximum(pb * (nb - 1.0), 0.0)
        draws = np.zeros_like(alpha)
        mask = alpha > EPS
        draws[mask] = rng.gamma(shape=alpha[mask], scale=1.0)
        total = draws.sum(axis=0, keepdims=True)
        good = total > EPS
        out[:, big] = np.where(
            good, draws * (nb / np.where(good, total, 1.0)), pb * nb
        )
    return out


def reproduction(
    data: np.ndarray, tensor: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    fec = np.ones(Z)
    fec[DRIVE] = FECUNDITY_DD
    female_w = data[:, 0, NEW_ADULT_AGE:].sum(axis=1) * fec[:, None, None]
    male_w = data[:, 1, NEW_ADULT_AGE:].sum(axis=1) * fec[:, None, None]
    total_female = female_w.sum(axis=0)
    total_male = male_w.sum(axis=0)
    female_freq = np.divide(
        female_w, total_female, out=np.zeros_like(female_w), where=total_female > 0
    )
    male_freq = np.divide(
        male_w, total_male, out=np.zeros_like(male_w), where=total_male > 0
    )
    prop = np.einsum("irc,jrc,ijk->krc", female_freq, male_freq, tensor)
    total_eggs = _v_poisson(rng, (EGGS * total_female).ravel()).reshape(
        total_female.shape
    )
    rows, cols = total_female.shape
    offspring = _v_multinomial(rng, total_eggs.ravel(), prop.reshape(Z, rows * cols))
    return offspring.reshape(Z, rows, cols)


def event_r(data: np.ndarray, newborns: np.ndarray, rng: np.random.Generator) -> None:
    female = _v_binomial(rng, newborns, SEX_RATIO)
    data[:, 0, 0] = female
    data[:, 1, 0] = newborns - female


def _density_scaling(data: np.ndarray, density_ref: float) -> np.ndarray:
    j0 = data[:, :, 0].sum(axis=(0, 1))
    j1 = data[:, :, 1].sum(axis=(0, 1))
    r = (j0 + 5.0 * j1) / density_ref
    return LAMBDA / ((LAMBDA - 1.0) * r + 1.0) * 2.0 / SF / EGGS


def event_s(data: np.ndarray, density_ref: float, rng: np.random.Generator) -> None:
    s1 = _density_scaling(data, density_ref)
    age0 = data[:, :, 0]
    total0 = age0.sum(axis=(0, 1))
    probs = np.divide(
        age0.reshape(Z * S, -1),
        total0.reshape(1, -1),
        out=np.zeros((Z * S, total0.size)),
        where=total0.reshape(1, -1) > 0,
    )
    draws = _v_multinomial(rng, (total0 * s1).ravel(), probs)
    data[:, :, 0] = draws.reshape(Z, S, *total0.shape)
    survival = (
        np.broadcast_to(SURVIVAL[:, :, None, None], data.shape).astype(float).copy()
    )
    survival[DRIVE, :, NEW_ADULT_AGE - 1] *= VIABILITY_DD
    data[:] = _v_binomial(rng, data, survival)


def event_a(data: np.ndarray) -> None:
    data[:, :, 1:] = data[:, :, :-1].copy()
    data[:, :, 0] = 0.0


def _continuous_binomial_vec(
    rng: np.random.Generator, n: np.ndarray, p: float
) -> np.ndarray:
    n = np.asarray(n, dtype=float)
    out = n * p
    big = n > 1.0 + EPS
    if big.any():
        conc = n[big] - 1.0
        ga = rng.gamma(shape=np.maximum(p * conc, EPS))
        gb = rng.gamma(shape=np.maximum((1.0 - p) * conc, EPS))
        denom = ga + gb
        prop = np.full_like(ga, p)
        np.divide(ga, denom, out=prop, where=denom > EPS)
        prop = np.where(denom > EPS, prop, p)
        out[big] = n[big] * prop
    return out


def cpu_migrate(
    data: np.ndarray,
    csr: tuple[np.ndarray, np.ndarray, np.ndarray],
    rate: float,
    rng: np.random.Generator,
) -> None:
    _, _, _, rows, cols = data.shape
    n = rows * cols
    indptr, dest, weights = csr
    adult_ages = A - NEW_ADULT_AGE
    planes = data[:, :, NEW_ADULT_AGE:].reshape(Z * S * adult_ages, n).copy()
    out = planes.copy()
    for src in range(n):
        vals = planes[:, src]
        outbound = _continuous_binomial_vec(rng, vals, rate)
        out[:, src] -= outbound
        lo, hi = indptr[src], indptr[src + 1]
        row_len = hi - lo
        if row_len == 0:
            continue
        probs = weights[lo:hi]
        conc = np.maximum(outbound - 1.0, 0.0)
        alpha = probs[None, :] * conc[:, None]
        draws = np.where(
            alpha > 0.0, rng.gamma(shape=np.maximum(alpha, EPS)), 0.0
        )
        total = draws.sum(axis=1, keepdims=True)
        distributed = np.where(
            total > EPS,
            draws * (outbound[:, None] / np.where(total > EPS, total, 1.0)),
            probs[None, :] * outbound[:, None],
        )
        small = (outbound <= 1.0)[:, None]
        distributed = np.where(small, probs[None, :] * outbound[:, None], distributed)
        out[:, dest[lo:hi]] += distributed
    data[:, :, NEW_ADULT_AGE:] = out.reshape(Z, S, adult_ages, rows, cols)


def select_demes(rows: int, cols: int) -> list[tuple[int, int]]:
    """Four demes on the centre-to-boundary line (0, 1/3, 2/3, 1)."""
    cr, cc = (rows - 1) // 2, (cols - 1) // 2
    points: list[tuple[int, int]] = []
    for fraction in (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0):
        r = int(round((1.0 - fraction) * cr))
        points.append((min(max(r, 0), rows - 1), cc))
    unique: list[tuple[int, int]] = []
    for point in points:
        if point not in unique:
            unique.append(point)
    return unique


def record(data: np.ndarray, selected: list[tuple[int, int]]) -> dict[str, object]:
    non_egg = data[:, :, 1:].sum(axis=(0, 1, 2))
    dd = data[DRIVE, :, 1:].sum(axis=(0, 1))
    juvenile = data[:, :, 1].sum(axis=(0, 1))
    drive_frac = np.divide(dd, non_egg, out=np.zeros_like(non_egg), where=non_egg > 0)
    juv_frac = np.divide(juvenile, non_egg, out=np.zeros_like(non_egg), where=non_egg > 0)
    rr, cc = np.mgrid[0 : data.shape[-2], 0 : data.shape[-1]]
    dist = np.sqrt(
        (rr - (data.shape[-2] - 1) / 2.0) ** 2
        + (cc - (data.shape[-1] - 1) / 2.0) ** 2
    )
    covered = drive_frac > 0.5
    front = float(dist[covered].max()) if covered.any() else 0.0
    sel = [(int(r), int(c)) for r, c in selected]
    return {
        "drive": np.array([drive_frac[r, c] for r, c in sel]),
        "non_egg": np.array([non_egg[r, c] for r, c in sel]),
        "juvenile": np.array([juv_frac[r, c] for r, c in sel]),
        "coverage": np.array([float((drive_frac > thr).sum()) for thr in COVERS]),
        "front": front,
        "total": float(non_egg.sum()),
        "drive_field": drive_frac,
    }
