"""Run both GPU stencil backends on the R2-bearing suppressive homing drive.

The model is the natal-style R-S-A tick with six genotypes from the three
alleles ``WT``, ``Drive`` and non-functional resistance ``R2``:

* ``WW`` and ``WD`` and ``W/R2`` females are fertile;
* ``DD``, ``D/R2`` and ``R2/R2`` females are sterile (no WT allele);
* all males are fertile; D-bearing genotypes carry the drive fitness cost.

The script runs ``python_based`` (CuPy) and ``rust_based`` (Rust) once each and
renders four time-slider heatmaps: D allele frequency, R2 allele frequency,
log WT count and log total non-egg count.  It is independent of the
consistency-check demo and does not compute any cross-backend statistics.

Run with the CuPy virtualenv and the Rust cdylib::

    source ~/.venvs/hex-cupy/bin/activate
    export LD_LIBRARY_PATH="/opt/conda/lib:/opt/conda/lib/python3.11/site-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH"
    export GPU_STENCIL_RS_LIB="$PWD/.venv/gpu_stencil_target/release/libgpu_stencil_rs.so"
    python hexagon_spatial_test/chasing_model/scripts/chasing_test.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import hex_plotting as plotting
import migration_reference as reference
import model_core as core
import numpy as np

HERE = Path(__file__).resolve().parent.parent
RESULTS = HERE / "results" / "chasing_test"
HTML_DIR = HERE / "results" / "html"
TENSOR_CACHE = HERE / "results" / "homing_tensor_6type_wd_r2.npy"
STRATEGIES = ("python_based", "rust_based")

Z = 6
WT, WD, WR2, DD, DR2, R2R2 = range(Z)
STERILE_FEMALE = (DD, DR2, R2R2)
DRIVE_FITNESS = 0.95


def _fitness_vector(drive_fitness: float) -> np.ndarray:
    """Return per-genotype fecundity: WT/R2 no cost, D-bearing cost."""
    return np.array(
        [1.0, np.sqrt(drive_fitness), 1.0, drive_fitness, drive_fitness, 1.0]
    )


def _load_tensor() -> np.ndarray:
    if not TENSOR_CACHE.exists():
        raise FileNotFoundError(
            f"missing cached 6-type offspring tensor: {TENSOR_CACHE}; "
            "generate it with the natal virtualenv"
        )
    tensor = np.load(TENSOR_CACHE)
    if tensor.shape != (Z, Z, Z):
        raise ValueError(f"expected offspring tensor shape {(Z, Z, Z)}, got {tensor.shape}")
    if not np.allclose(tensor.sum(axis=2), 1.0):
        raise ValueError("offspring tensor rows must sum to 1")
    # Natal orders unordered genotypes as WW, WD, W/R2, DD, D/R2, R2/R2.
    for index in (WT, DD, R2R2):
        if not np.isclose(tensor[index, index, index], 1.0):
            raise ValueError("unexpected offspring-tensor genotype ordering")
    return tensor


def _base_age_vectors() -> tuple[np.ndarray, np.ndarray]:
    ages = core.age_vector()
    base_f = np.zeros(core.A)
    base_m = np.zeros(core.A)
    base_f[1] = ages[1] * 0.5
    base_m[1] = ages[1] * 0.5
    base_f[core.NEW_ADULT_AGE :] = ages[2 + core.M :]
    base_m[core.NEW_ADULT_AGE : core.NEW_ADULT_AGE + core.M] = ages[
        2 : 2 + core.M
    ]
    return base_f, base_m


def _initial_state_wt(rows: int, cols: int, scale: float) -> np.ndarray:
    base_f, base_m = _base_age_vectors()
    data = np.zeros((Z, core.S, core.A, rows, cols))
    data[WT, 0] = base_f[:, None, None]
    data[WT, 1] = base_m[:, None, None]
    return data * scale


def _release_wd(
    data: np.ndarray,
    rows: int,
    cols: int,
    radius: float,
    release_fraction: float,
) -> None:
    """Release heterozygous WD females and males in a central disc."""
    total = float(data[:, :, 1:].sum())
    release_total = release_fraction * total
    rr, cc = np.mgrid[0:rows, 0:cols]
    mask = (rr - (rows - 1) / 2.0) ** 2 + (cc - (cols - 1) / 2.0) ** 2 <= radius**2
    n_cells = int(mask.sum())
    if n_cells == 0:
        raise ValueError("release disc contains no demes")
    per_sex = release_total / (2.0 * n_cells)
    data[WD, 0, core.NEW_ADULT_AGE, mask] += per_sex
    data[WD, 1, core.NEW_ADULT_AGE, mask] += per_sex


def _reproduction_suppression(
    data: np.ndarray,
    tensor: np.ndarray,
    rng: np.random.Generator,
    drive_fitness: float,
) -> np.ndarray:
    """Reproduce with DD/D-R2/R2-R2 females sterile and drive fitness costs."""
    fitness = _fitness_vector(drive_fitness)
    female_fec = np.ones(Z)
    female_fec[list(STERILE_FEMALE)] = 0.0
    female_fec *= fitness
    male_fec = fitness
    female_w = data[:, 0, core.NEW_ADULT_AGE :].sum(axis=1) * female_fec[
        :, None, None
    ]
    male_w = data[:, 1, core.NEW_ADULT_AGE :].sum(axis=1) * male_fec[:, None, None]
    total_female = female_w.sum(axis=0)
    total_male = male_w.sum(axis=0)
    female_freq = np.divide(
        female_w, total_female, out=np.zeros_like(female_w), where=total_female > 0
    )
    male_freq = np.divide(
        male_w, total_male, out=np.zeros_like(male_w), where=total_male > 0
    )
    prop = np.einsum("irc,jrc,ijk->krc", female_freq, male_freq, tensor)
    total_eggs = core._v_poisson(rng, (core.EGGS * total_female).ravel()).reshape(
        total_female.shape
    )
    rows, cols = total_female.shape
    offspring = core._v_multinomial(
        rng, total_eggs.ravel(), prop.reshape(Z, rows * cols)
    )
    return offspring.reshape(Z, rows, cols)


def _event_s(data: np.ndarray, density_ref: float, rng: np.random.Generator) -> None:
    s1 = core._density_scaling(data, density_ref)
    age0 = data[:, :, 0]
    total0 = age0.sum(axis=(0, 1))
    probs = np.divide(
        age0.reshape(Z * core.S, -1),
        total0.reshape(1, -1),
        out=np.zeros((Z * core.S, total0.size)),
        where=total0.reshape(1, -1) > 0,
    )
    draws = core._v_multinomial(rng, (total0 * s1).ravel(), probs)
    data[:, :, 0] = draws.reshape(Z, core.S, *total0.shape)
    survival = (
        np.broadcast_to(core.SURVIVAL[:, :, None, None], data.shape)
        .astype(float)
        .copy()
    )
    data[:] = core._v_binomial(rng, data, survival)


def _field_denominator(data: np.ndarray) -> np.ndarray:
    return data[:, :, 1:].sum(axis=(0, 1, 2))


def _allele_frequency_field(
    data: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    counts = (data[:, :, 1:] * weights[:, None, None, None, None]).sum(
        axis=(0, 1, 2)
    )
    non_egg = _field_denominator(data)
    return np.divide(
        counts, 2.0 * non_egg, out=np.zeros_like(non_egg), where=non_egg > 0
    )


def _d_frequency_field(data: np.ndarray) -> np.ndarray:
    weights = np.array([0.0, 1.0, 0.0, 2.0, 1.0, 0.0])
    return _allele_frequency_field(data, weights)


def _r2_frequency_field(data: np.ndarray) -> np.ndarray:
    weights = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 2.0])
    return _allele_frequency_field(data, weights)


def _wt_field(data: np.ndarray) -> np.ndarray:
    return data[WT, :, 1:].sum(axis=(0, 1))


def _total_field(data: np.ndarray) -> np.ndarray:
    return _field_denominator(data)


def _make_migrator(
    strategy: str, rows: int, cols: int, n_planes: int, kernel: np.ndarray
):
    if strategy == "python_based":
        from direct_stencil_migration_cupy import CuPyStencilMigrator

        return CuPyStencilMigrator(rows, cols, n_planes, kernel)
    from gpu_stencil_rs import GpuStencilMigrator

    return GpuStencilMigrator(rows, cols, n_planes, kernel)


def _warmup(migrator, rows: int, cols: int, n_planes: int) -> None:
    migrator.upload(np.ones((n_planes, rows * cols), dtype=np.float32))
    migrator.run(0.5, 0, 0)


def _migrate(
    data: np.ndarray,
    rate: float,
    seed: int,
    tick: int,
    migrator,
) -> dict[str, float]:
    rows, cols = data.shape[-2:]
    n_planes = data.shape[0] * data.shape[1] * (data.shape[2] - core.NEW_ADULT_AGE)
    planes = data[:, :, core.NEW_ADULT_AGE :].reshape(n_planes, rows * cols)
    t0 = time.perf_counter()
    migrator.upload(planes)
    t1 = time.perf_counter()
    migrator.run(rate, seed, tick)
    t2 = time.perf_counter()
    migrated = migrator.download()
    t3 = time.perf_counter()
    data[:, :, core.NEW_ADULT_AGE :] = migrated.astype(np.float64).reshape(
        data.shape[0],
        data.shape[1],
        data.shape[2] - core.NEW_ADULT_AGE,
        rows,
        cols,
    )
    return {
        "transfer_in": t1 - t0,
        "compute": t2 - t1,
        "transfer_out": t3 - t2,
        "total": t3 - t0,
    }


def _burn_in(
    rows: int, cols: int, tensor: np.ndarray, cfg: dict
) -> tuple[np.ndarray, float]:
    """Run WT-only R-S-A for the burn-in window (uniform WT, no migration)."""
    data = _initial_state_wt(rows, cols, cfg["scale"])
    rng = np.random.default_rng(cfg["seed"])
    density_ref = core.DENSITY_REF * cfg["scale"]
    start = time.perf_counter()
    for _ in range(cfg["burn_in"]):
        newborns = _reproduction_suppression(
            data, tensor, rng, cfg["drive_fitness"]
        )
        core.event_r(data, newborns, rng)
        _event_s(data, density_ref, rng)
        core.event_a(data)
    return data, time.perf_counter() - start


def _run_backend(
    strategy: str,
    initial: np.ndarray,
    tensor: np.ndarray,
    kernel: np.ndarray,
    cfg: dict,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    rows, cols = initial.shape[-2:]
    n_planes = Z * core.S * (core.A - core.NEW_ADULT_AGE)
    start = time.perf_counter()
    migrator = _make_migrator(strategy, rows, cols, n_planes, kernel)
    _warmup(migrator, rows, cols, n_planes)

    data = initial.copy()
    rng = np.random.default_rng(cfg["seed"])
    density_ref = core.DENSITY_REF * cfg["scale"]
    d_freq = np.zeros((cfg["ticks"] + 1, rows, cols))
    r2_freq = np.zeros_like(d_freq)
    wt = np.zeros_like(d_freq)
    total = np.zeros_like(d_freq)
    d_freq[0] = _d_frequency_field(data)
    r2_freq[0] = _r2_frequency_field(data)
    wt[0] = _wt_field(data)
    total[0] = _total_field(data)
    migration_seconds = 0.0
    transfer_in_seconds = 0.0
    compute_seconds = 0.0
    transfer_out_seconds = 0.0
    loop_start = time.perf_counter()
    for tick in range(1, cfg["ticks"] + 1):
        newborns = _reproduction_suppression(
            data, tensor, rng, cfg["drive_fitness"]
        )
        core.event_r(data, newborns, rng)
        _event_s(data, density_ref, rng)
        core.event_a(data)
        parts = _migrate(
            data,
            rate=cfg["rate"],
            seed=cfg["seed"] + 100000,
            tick=tick,
            migrator=migrator,
        )
        migration_seconds += parts["total"]
        transfer_in_seconds += parts["transfer_in"]
        compute_seconds += parts["compute"]
        transfer_out_seconds += parts["transfer_out"]
        d_freq[tick] = _d_frequency_field(data)
        r2_freq[tick] = _r2_frequency_field(data)
        wt[tick] = _wt_field(data)
        total[tick] = _total_field(data)
    wall_seconds = time.perf_counter() - loop_start
    total_elapsed = time.perf_counter() - start
    return (
        {"d_freq": d_freq, "r2_freq": r2_freq, "wt": wt, "total": total},
        {
            "wall_seconds": wall_seconds,
            "migration_seconds": migration_seconds,
            "transfer_in_seconds": transfer_in_seconds,
            "compute_seconds": compute_seconds,
            "transfer_out_seconds": transfer_out_seconds,
            "total_elapsed_seconds": total_elapsed,
            "ticks": cfg["ticks"],
        },
    )


def _html(
    frames: list[str],
    frame_ticks: list[int],
    timing: dict[str, dict[str, float]],
    cfg: dict,
    title: str,
) -> str:
    timing_rows = "".join(
        f"<tr><td>{strategy}</td>"
        f"<td>{timing[strategy]['wall_seconds']:.3f}</td>"
        f"<td>{timing[strategy]['migration_seconds']:.3f}</td>"
        f"<td>{timing[strategy]['transfer_in_seconds']:.3f} / "
        f"{timing[strategy]['compute_seconds']:.3f} / "
        f"{timing[strategy]['transfer_out_seconds']:.3f}</td>"
        f"<td>{timing[strategy]['total_elapsed_seconds']:.3f}</td></tr>"
        for strategy in STRATEGIES
        if strategy in timing
    )
    frames_js = ",".join(f'"{frame}"' for frame in frames)
    ticks_js = ",".join(str(tick) for tick in frame_ticks)
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>{title}</title>
<style>body{{font-family:sans-serif;text-align:center;margin:8px}}img{{max-width:96vw}}#bar{{margin:6px}}input[type=range]{{width:60%}}</style>
</head><body>
<h3>{title}</h3>
<h4>两种 GPU stencil 后端的单次运行耗时（不做一致性检验）。
wall 是 R-S-A + migration 的循环时间；migration 是 wall 的子集；
in/compute/out 为 H2D/计算/D2H；总实际耗时包含 migrator 创建与 warmup。</h4>
<table border="1" cellpadding="4" style="margin:auto;border-collapse:collapse">
<tr><th>后端</th><th>wall（秒）</th><th>migration（秒）</th>
<th>in / compute / out（秒）</th><th>总实际耗时（秒）</th></tr>
{timing_rows}
</table>
<p>配置：{cfg['arena']}×{cfg['arena']}，k{cfg['kernel_size']}/avd={cfg['avd']:g}，
rate={cfg['rate']:g}，scale={cfg['scale']:g}，burn-in={cfg['burn_in']} ticks，
释放后 {cfg['ticks']} ticks，R=1，3 等位基因（WT/Drive/R2），
释放量={cfg['release_fraction']:.2%}（平衡非卵总量，中心半径 {cfg['release_radius']:g}），
drive fitness={cfg['drive_fitness']:g}。
每行：D 频率、R2 频率、WT 个体数 log10、总非卵数 log10；列为两个后端。</p>
<div id="bar"><button id="play">播放</button>
<input id="slider" type="range" min="0" max="{len(frames) - 1}" value="0">
<span id="lbl">tick {frame_ticks[0]}</span></div>
<img id="frame" src="data:image/jpeg;base64,{frames[0]}">
<script>
const frames=[{frames_js}];
const frameTicks=[{ticks_js}];let i=0,timer=null;
const img=document.getElementById('frame'),sl=document.getElementById('slider'),lbl=document.getElementById('lbl');
function show(k){{i=k;img.src='data:image/jpeg;base64,'+frames[i];sl.value=i;lbl.textContent='tick '+frameTicks[i];}}
sl.oninput=()=>show(+sl.value);
document.getElementById('play').onclick=function(){{if(timer){{clearInterval(timer);timer=null;this.textContent='播放';}}else{{this.textContent='暂停';timer=setInterval(()=>show((i+1)%frames.length),300);}}}};
</script></body></html>"""


def _parse_strategies(value: str) -> tuple[str, ...]:
    strategies = tuple(part.strip() for part in value.split(",") if part.strip())
    allowed = set(STRATEGIES)
    if not strategies or any(strategy not in allowed for strategy in strategies):
        raise ValueError(f"strategies must be a subset of {sorted(allowed)}")
    return strategies


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="chasing_test")
    parser.add_argument("--arena", type=int, default=61)
    parser.add_argument("--kernel-size", type=int, default=11)
    parser.add_argument("--avd", type=float, default=3.0)
    parser.add_argument("--rate", type=float, default=1.0)
    parser.add_argument("--scale", type=float, default=10.0)
    parser.add_argument("--burn-in", type=int, default=20)
    parser.add_argument("--ticks", type=int, default=250)
    parser.add_argument("--release-radius", type=float, default=3.0)
    parser.add_argument("--release-fraction", type=float, default=0.01)
    parser.add_argument("--drive-fitness", type=float, default=DRIVE_FITNESS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=None,
        help="frame sampling interval; default 10 for >=1000 ticks, else 1",
    )
    parser.add_argument("--strategies", default="python_based,rust_based")
    args = parser.parse_args()

    strategies = _parse_strategies(args.strategies)
    frame_stride = (
        args.frame_stride
        if args.frame_stride is not None
        else (10 if args.ticks >= 1000 else 1)
    )
    cfg = {
        "name": args.name,
        "arena": args.arena,
        "kernel_size": args.kernel_size,
        "avd": args.avd,
        "rate": args.rate,
        "scale": args.scale,
        "burn_in": args.burn_in,
        "ticks": args.ticks,
        "release_radius": args.release_radius,
        "release_fraction": args.release_fraction,
        "seed": args.seed,
        "frame_stride": max(1, frame_stride),
        "strategies": list(strategies),
        "genotypes": ["WW", "WD", "W/R2", "DD", "D/R2", "R2/R2"],
        "drive_fitness": args.drive_fitness,
    }
    rows = cols = cfg["arena"]
    kernel = reference.hex_gaussian(cfg["kernel_size"], cfg["avd"])
    tensor = _load_tensor()
    initial, burn_in_seconds = _burn_in(rows, cols, tensor, cfg)
    _release_wd(
        initial,
        rows,
        cols,
        cfg["release_radius"],
        cfg["release_fraction"],
    )

    fields: dict[str, dict[str, np.ndarray]] = {}
    timing: dict[str, dict[str, float]] = {}
    for strategy in strategies:
        print(f"[run] {strategy}: {cfg['ticks']} ticks ...", flush=True)
        fields[strategy], timing[strategy] = _run_backend(
            strategy, initial, tensor, kernel, cfg
        )

    frame_indices = list(range(0, cfg["ticks"] + 1, cfg["frame_stride"]))
    if frame_indices[-1] != cfg["ticks"]:
        frame_indices.append(cfg["ticks"])

    d_freq_fields = {
        strategy: fields[strategy]["d_freq"][frame_indices] for strategy in strategies
    }
    r2_freq_fields = {
        strategy: fields[strategy]["r2_freq"][frame_indices] for strategy in strategies
    }
    wt_log_fields = {
        strategy: np.log10(1.0 + fields[strategy]["wt"][frame_indices])
        for strategy in strategies
    }
    total_log_fields = {
        strategy: np.log10(1.0 + fields[strategy]["total"][frame_indices])
        for strategy in strategies
    }
    max_wt = max(float(arr.max()) for arr in wt_log_fields.values())
    max_total = max(float(arr.max()) for arr in total_log_fields.values())
    max_wt = max(max_wt, 1e-6)
    max_total = max(max_total, 1e-6)

    metric_fields = {
        "d_freq": d_freq_fields,
        "r2_freq": r2_freq_fields,
        "wt_log": wt_log_fields,
        "total_log": total_log_fields,
    }
    frames = plotting.render_metric_grid_frames(
        metric_fields,
        rows,
        cols,
        f"chasing: {cfg['name']}",
        methods=strategies,
        metric_order=("d_freq", "r2_freq", "wt_log", "total_log"),
        metric_labels={
            "d_freq": "D frequency",
            "r2_freq": "R2 frequency",
            "wt_log": "log10(1 + WT count)",
            "total_log": "log10(1 + total non-egg)",
        },
        cmaps={
            "d_freq": "viridis",
            "r2_freq": "viridis",
            "wt_log": "magma",
            "total_log": "magma",
        },
        ranges={
            "d_freq": (0.0, 1.0),
            "r2_freq": (0.0, 1.0),
            "wt_log": (0.0, max_wt),
            "total_log": (0.0, max_total),
        },
        tick_labels=frame_indices,
        dpi=70,
    )

    HTML_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = RESULTS if cfg["name"] == "chasing_test" else RESULTS / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    html = HTML_DIR / (
        "chasing_test.html" if cfg["name"] == "chasing_test" else f"chasing_test_{cfg['name']}.html"
    )
    html.write_text(
        _html(
            frames,
            frame_indices,
            timing,
            cfg,
            f"Chasing R2 抑制型 homing drive：{cfg['name']}",
        ),
        encoding="utf-8",
    )
    summary = {
        "config": cfg,
        "burn_in_seconds": burn_in_seconds,
        "timing": timing,
        "final_d_freq_mean": {
            strategy: float(fields[strategy]["d_freq"][-1].mean())
            for strategy in strategies
        },
        "final_r2_freq_mean": {
            strategy: float(fields[strategy]["r2_freq"][-1].mean())
            for strategy in strategies
        },
        "final_wt_mean": {
            strategy: float(fields[strategy]["wt"][-1].mean())
            for strategy in strategies
        },
        "final_total_mean": {
            strategy: float(fields[strategy]["total"][-1].mean())
            for strategy in strategies
        },
        "html": str(html.relative_to(HERE)),
        "frames": len(frame_indices),
        "frame_ticks": frame_indices,
        "max_wt_log10": max_wt,
        "max_total_log10": max_total,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
