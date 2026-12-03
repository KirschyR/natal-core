"""Run both GPU stencil backends on the suppressive homing-drive model.

This script is intentionally separate from the consistency-check demo.  It runs
one suppressive-drive trajectory per backend, renders a time-slider hex heatmap
of the carrier frequency, and reports the wall/migration/H2D-compute-D2H timing
for each backend.  No cross-backend consistency metric is computed.

The model keeps the natal-style R-S-A tick; it does not introduce a separate
generation mode.  Burn-in is WT-only (20 ticks), and the drive is released as
heterozygous ``WD`` females and males in the centre afterwards.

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
STRATEGIES = ("python_based", "rust_based")


def _release_wd(
    data: np.ndarray,
    rows: int,
    cols: int,
    radius: float,
    release_fraction: float,
) -> None:
    """Release heterozygous WD females and males in a central disc.

    The released amount is ``release_fraction`` of the post-burn-in non-egg
    population, split equally between the two sexes and spread uniformly over
    the disc.
    """
    total = float(data[:, :, 1:].sum())
    release_total = release_fraction * total
    rr, cc = np.mgrid[0:rows, 0:cols]
    mask = (rr - (rows - 1) / 2.0) ** 2 + (cc - (cols - 1) / 2.0) ** 2 <= radius**2
    n_cells = int(mask.sum())
    if n_cells == 0:
        raise ValueError("release disc contains no demes")
    per_sex = release_total / (2.0 * n_cells)
    data[1, 0, core.NEW_ADULT_AGE, mask] += per_sex
    data[1, 1, core.NEW_ADULT_AGE, mask] += per_sex


def _reproduction_suppression(
    data: np.ndarray, tensor: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Reproduce with DD females sterile and WD/WW females fertile."""
    female_fec = np.array([1.0, 1.0, 0.0])
    male_fec = np.ones(core.Z)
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
        rng, total_eggs.ravel(), prop.reshape(core.Z, rows * cols)
    )
    return offspring.reshape(core.Z, rows, cols)


def _carrier_field(data: np.ndarray) -> np.ndarray:
    """Return the per-deme carrier (WD+DD) fraction over non-egg ages."""
    carrier = data[1:3, :, 1:].sum(axis=(0, 1, 2))
    non_egg = data[:, :, 1:].sum(axis=(0, 1, 2))
    return np.divide(
        carrier, non_egg, out=np.zeros_like(non_egg), where=non_egg > 0
    )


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
    data = core.initial_state(rows, cols, 0.0, 0.0, cfg["scale"])
    rng = np.random.default_rng(cfg["seed"])
    density_ref = core.DENSITY_REF * cfg["scale"]
    start = time.perf_counter()
    for _ in range(cfg["burn_in"]):
        newborns = core.reproduction(data, tensor, rng)
        core.event_r(data, newborns, rng)
        core.event_s(data, density_ref, rng)
        core.event_a(data)
    return data, time.perf_counter() - start


def _run_backend(
    strategy: str,
    initial: np.ndarray,
    tensor: np.ndarray,
    kernel: np.ndarray,
    cfg: dict,
) -> tuple[np.ndarray, dict[str, float]]:
    rows, cols = initial.shape[-2:]
    n_planes = core.Z * core.S * (core.A - core.NEW_ADULT_AGE)
    start = time.perf_counter()
    migrator = _make_migrator(strategy, rows, cols, n_planes, kernel)
    _warmup(migrator, rows, cols, n_planes)

    data = initial.copy()
    rng = np.random.default_rng(cfg["seed"])
    density_ref = core.DENSITY_REF * cfg["scale"]
    fields = np.zeros((cfg["ticks"] + 1, rows, cols))
    fields[0] = _carrier_field(data)
    migration_seconds = 0.0
    transfer_in_seconds = 0.0
    compute_seconds = 0.0
    transfer_out_seconds = 0.0
    loop_start = time.perf_counter()
    for tick in range(1, cfg["ticks"] + 1):
        newborns = _reproduction_suppression(data, tensor, rng)
        core.event_r(data, newborns, rng)
        core.event_s(data, density_ref, rng)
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
        fields[tick] = _carrier_field(data)
    wall_seconds = time.perf_counter() - loop_start
    total_elapsed = time.perf_counter() - start
    return fields, {
        "wall_seconds": wall_seconds,
        "migration_seconds": migration_seconds,
        "transfer_in_seconds": transfer_in_seconds,
        "compute_seconds": compute_seconds,
        "transfer_out_seconds": transfer_out_seconds,
        "total_elapsed_seconds": total_elapsed,
        "ticks": cfg["ticks"],
    }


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
释放后 {cfg['ticks']} ticks，R=1，dc={cfg['dc']:g}，
释放量={cfg['release_fraction']:.2%}（平衡非卵总量，中心半径 {cfg['release_radius']:g}）。
热图显示 carrier（WD+DD）频率；时间轴按实际 tick 标注。</p>
<div id="bar"><button id="play">播放</button>
<input id="slider" type="range" min="0" max="{len(frames) - 1}" value="0">
<span id="lbl">tick {frame_ticks[0]}</span></div>
<img id="frame" src="data:image/png;base64,{frames[0]}">
<script>
const frames=[{frames_js}];const frameTicks=[{ticks_js}];let i=0,timer=null;
const img=document.getElementById('frame'),sl=document.getElementById('slider'),lbl=document.getElementById('lbl');
function show(k){{i=k;img.src='data:image/png;base64,'+frames[i];sl.value=i;lbl.textContent='tick '+frameTicks[i];}}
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
    parser.add_argument("--ticks", type=int, default=500)
    parser.add_argument("--dc", type=float, default=0.9405)
    parser.add_argument("--release-radius", type=float, default=3.0)
    parser.add_argument("--release-fraction", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--frame-stride", type=int, default=5)
    parser.add_argument("--strategies", default="python_based,rust_based")
    args = parser.parse_args()

    strategies = _parse_strategies(args.strategies)
    cfg = {
        "name": args.name,
        "arena": args.arena,
        "kernel_size": args.kernel_size,
        "avd": args.avd,
        "rate": args.rate,
        "scale": args.scale,
        "burn_in": args.burn_in,
        "ticks": args.ticks,
        "dc": args.dc,
        "release_radius": args.release_radius,
        "release_fraction": args.release_fraction,
        "seed": args.seed,
        "frame_stride": max(1, args.frame_stride),
        "strategies": list(strategies),
    }
    rows = cols = cfg["arena"]
    kernel = reference.hex_gaussian(cfg["kernel_size"], cfg["avd"])
    tensor = core.homing_tensor(cfg["dc"])
    initial, burn_in_seconds = _burn_in(rows, cols, tensor, cfg)
    _release_wd(
        initial,
        rows,
        cols,
        cfg["release_radius"],
        cfg["release_fraction"],
    )

    fields: dict[str, np.ndarray] = {}
    timing: dict[str, dict[str, float]] = {}
    for strategy in strategies:
        print(f"[run] {strategy}: {cfg['ticks']} ticks ...", flush=True)
        fields[strategy], timing[strategy] = _run_backend(
            strategy, initial, tensor, kernel, cfg
        )

    frame_indices = list(range(0, cfg["ticks"] + 1, cfg["frame_stride"]))
    if frame_indices[-1] != cfg["ticks"]:
        frame_indices.append(cfg["ticks"])
    mean_fields = {strategy: fields[strategy][frame_indices] for strategy in strategies}
    frames = plotting.render_frames(
        mean_fields,
        rows,
        cols,
        f"suppressive homing drive: {cfg['name']}",
        methods=strategies,
        cbar_label="carrier fraction",
        tick_labels=frame_indices,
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
            f"Chasing 抑制型 homing drive：{cfg['name']}",
        ),
        encoding="utf-8",
    )
    summary = {
        "config": cfg,
        "burn_in_seconds": burn_in_seconds,
        "timing": timing,
        "final_carrier_mean": {
            strategy: float(fields[strategy][-1].mean()) for strategy in strategies
        },
        "html": str(html.relative_to(HERE)),
        "frames": len(frames),
        "frame_ticks": frame_indices,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
