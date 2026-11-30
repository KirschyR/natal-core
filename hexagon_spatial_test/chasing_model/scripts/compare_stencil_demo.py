"""Full-model demo: CPU CSR, CuPy stencil, and Rust CUDA stencil.

Runs the same three-type RSA hex population as ``model_core.py`` and swaps
only the migration backend:

* ``cpu``         -- NumPy mirror of natal's continuous CSR;
* ``gpu_stencil`` -- the same two-pass stencil via CuPy RawKernel;
* ``rust_stencil`` -- the same algorithm in the standalone Rust CUDA cdylib.

The GPU lifecycle stays on the CPU, so each tick copies adult planes to the GPU
and back.  Timing is per replicate; GPU strategies include H2D, GPU compute,
and D2H, reported separately.

The script does not require natal: the homing tensor is loaded from a cached
``.npy`` when natal is unavailable.  Run it with the CuPy virtualenv.

    ~/.venvs/hex-cupy/bin/python hexagon_spatial_test/chasing_model/scripts/compare_stencil_demo.py \
        --configs small --reps 50 --jobs 8
"""

from __future__ import annotations

import argparse
import base64
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import consistency_metrics as consistency  # noqa: E402
import direct_stencil_migration as stencil  # noqa: E402
import hex_plotting as plotting  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import migration_reference as reference  # noqa: E402
import model_core as core  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
RESULTS = HERE / "results" / "stencil_demo"
HTML_DIR = HERE / "results" / "html"
OPERATOR_JSON = HERE / "results" / "operator_consistency.json"
STRATEGIES = ("cpu", "gpu_stencil", "rust_stencil")
DISPLAY = ("cpu", "gpu_stencil", "rust_stencil")
COLORS = {
    "cpu": "tab:blue",
    "gpu_stencil": "tab:green",
    "rust_stencil": "tab:red",
}
_CUPY_MIGRATORS: dict[tuple, object] = {}
_RUST_MIGRATORS: dict[tuple, object] = {}

CONFIGS = [
    {
        "name": "small",
        "arena": 15,
        "kernel_size": 7,
        "avd": 0.8,
        "ticks": 100,
        "reps": 50,
        "scale": 100.0,
        "migration_rate": 0.5,
    },
    {
        "name": "large",
        "arena": 31,
        "kernel_size": 11,
        "avd": 1.5,
        "ticks": 100,
        "reps": 3,
        "scale": 100.0,
        "migration_rate": 0.5,
    },
]


def stencil_migrate_data(
    data: np.ndarray, kernel: np.ndarray, rate: float, seed: int, tick: int
) -> None:
    """Migrate the adult planes of one full-model state with the stencil."""
    rows, cols = data.shape[-2:]
    planes = data[:, :, core.NEW_ADULT_AGE :].reshape(-1, rows * cols)
    migrated, _ = stencil.stencil_migrate_planes(
        planes, rows, cols, kernel, rate, seed, tick
    )
    data[:, :, core.NEW_ADULT_AGE :] = migrated.reshape(
        data.shape[0], data.shape[1], data.shape[2] - core.NEW_ADULT_AGE, rows, cols
    )


def _cupy_migrator(rows: int, cols: int, n_planes: int, kernel: np.ndarray):
    """Return a cached CuPy RawKernel migrator for this geometry."""
    from direct_stencil_migration_cupy import CuPyStencilMigrator

    key = (rows, cols, n_planes, kernel.tobytes())
    migrator = _CUPY_MIGRATORS.get(key)
    if migrator is None:
        migrator = CuPyStencilMigrator(rows, cols, n_planes, kernel)
        _CUPY_MIGRATORS[key] = migrator
    return migrator


def stencil_migrate_data_gpu(
    data: np.ndarray, kernel: np.ndarray, rate: float, seed: int, tick: int
) -> dict[str, float]:
    """Migrate adult planes with the CuPy CUDA stencil and time the transfers."""
    rows, cols = data.shape[-2:]
    n_planes = data.shape[0] * data.shape[1] * (data.shape[2] - core.NEW_ADULT_AGE)
    planes = data[:, :, core.NEW_ADULT_AGE :].reshape(n_planes, rows * cols)
    migrator = _cupy_migrator(rows, cols, n_planes, kernel)
    t0 = time.perf_counter()
    migrator.upload(planes)
    t1 = time.perf_counter()
    migrator.run(rate, seed, tick)
    t2 = time.perf_counter()
    migrated = migrator.download()
    t3 = time.perf_counter()
    data[:, :, core.NEW_ADULT_AGE :] = migrated.astype(np.float64).reshape(
        data.shape[0], data.shape[1], data.shape[2] - core.NEW_ADULT_AGE, rows, cols
    )
    return {
        "transfer_in": t1 - t0,
        "compute": t2 - t1,
        "transfer_out": t3 - t2,
        "total": t3 - t0,
    }


def _gpu_warmup(
    rows: int, cols: int, n_planes: int, kernel: np.ndarray, methods: tuple[str, ...]
) -> None:
    """Initialize CUDA contexts and geometry caches outside the timing loop."""
    if "gpu_stencil" in methods:
        migrator = _cupy_migrator(rows, cols, n_planes, kernel)
        migrator.upload(np.ones((n_planes, rows * cols), dtype=np.float32))
        migrator.run(0.5, 0, 0)
    if "rust_stencil" in methods:
        migrator = _rust_migrator(rows, cols, n_planes, kernel)
        migrator.upload(np.ones((n_planes, rows * cols), dtype=np.float32))
        migrator.run(0.5, 0, 0)


def _rust_migrator(rows: int, cols: int, n_planes: int, kernel: np.ndarray):
    """Return a cached Rust cdylib migrator for this geometry."""
    from gpu_stencil_rs import GpuStencilMigrator

    key = (rows, cols, n_planes, kernel.tobytes())
    migrator = _RUST_MIGRATORS.get(key)
    if migrator is None:
        migrator = GpuStencilMigrator(rows, cols, n_planes, kernel)
        _RUST_MIGRATORS[key] = migrator
    return migrator


def stencil_migrate_data_rust(
    data: np.ndarray, kernel: np.ndarray, rate: float, seed: int, tick: int
) -> dict[str, float]:
    """Migrate adult planes with the Rust cdylib stencil and time the transfers."""
    rows, cols = data.shape[-2:]
    n_planes = data.shape[0] * data.shape[1] * (data.shape[2] - core.NEW_ADULT_AGE)
    planes = data[:, :, core.NEW_ADULT_AGE :].reshape(n_planes, rows * cols)
    migrator = _rust_migrator(rows, cols, n_planes, kernel)
    t0 = time.perf_counter()
    migrator.upload(planes)
    t1 = time.perf_counter()
    migrator.run(rate, seed, tick)
    t2 = time.perf_counter()
    migrated = migrator.download()
    t3 = time.perf_counter()
    data[:, :, core.NEW_ADULT_AGE :] = migrated.astype(np.float64).reshape(
        data.shape[0], data.shape[1], data.shape[2] - core.NEW_ADULT_AGE, rows, cols
    )
    return {
        "transfer_in": t1 - t0,
        "compute": t2 - t1,
        "transfer_out": t3 - t2,
        "total": t3 - t0,
    }


def run_replicate(
    strategy: str,
    cfg: dict,
    seed: int,
    selected: list[tuple[int, int]],
    tensor: np.ndarray,
    csr: tuple[np.ndarray, np.ndarray, np.ndarray],
    kernel: np.ndarray,
) -> dict:
    """Run one replicate for one migration strategy."""
    replicate_start = time.perf_counter()
    rows = cols = cfg["arena"]
    rng_life = np.random.default_rng(seed)
    rng_mig = np.random.default_rng(seed + 100000)
    scale = float(cfg.get("scale", 1.0))
    rate = float(cfg.get("migration_rate", 0.5))
    density_ref = core.DENSITY_REF * scale
    data = core.initial_state(rows, cols, core.RELEASE_RADIUS, core.RELEASE_MULTIPLE, scale)
    ticks = cfg["ticks"]
    drive = np.zeros((ticks + 1, len(selected)))
    non_egg = np.zeros_like(drive)
    juvenile = np.zeros_like(drive)
    coverage = np.zeros((ticks + 1, len(core.COVERS)))
    front = np.zeros(ticks + 1)
    total = np.zeros(ticks + 1)
    fields = np.zeros((ticks + 1, rows, cols))
    migration_seconds = 0.0
    transfer_in_seconds = 0.0
    compute_seconds = 0.0
    transfer_out_seconds = 0.0

    def capture(t: int) -> None:
        rec = core.record(data, selected)
        drive[t] = rec["drive"]
        non_egg[t] = rec["non_egg"]
        juvenile[t] = rec["juvenile"]
        coverage[t] = rec["coverage"]
        front[t] = rec["front"]
        total[t] = rec["total"]
        fields[t] = rec["drive_field"]

    capture(0)
    for t in range(1, ticks + 1):
        newborns = core.reproduction(data, tensor, rng_life)
        core.event_r(data, newborns, rng_life)
        core.event_s(data, density_ref, rng_life)
        core.event_a(data)
        t0 = time.perf_counter()
        if strategy == "cpu":
            core.cpu_migrate(data, csr, rate, rng_mig)
            elapsed = time.perf_counter() - t0
            migration_seconds += elapsed
            compute_seconds += elapsed
        elif strategy == "stencil":
            stencil_migrate_data(data, kernel, rate, seed + 100000, t)
            elapsed = time.perf_counter() - t0
            migration_seconds += elapsed
            compute_seconds += elapsed
        elif strategy == "gpu_stencil":
            parts = stencil_migrate_data_gpu(data, kernel, rate, seed + 100000, t)
            migration_seconds += parts["total"]
            transfer_in_seconds += parts["transfer_in"]
            compute_seconds += parts["compute"]
            transfer_out_seconds += parts["transfer_out"]
        else:
            parts = stencil_migrate_data_rust(data, kernel, rate, seed + 100000, t)
            migration_seconds += parts["total"]
            transfer_in_seconds += parts["transfer_in"]
            compute_seconds += parts["compute"]
            transfer_out_seconds += parts["transfer_out"]
        capture(t)
    return {
        "drive": drive,
        "non_egg": non_egg,
        "juvenile": juvenile,
        "coverage": coverage,
        "front": front,
        "total": total,
        "fields": fields,
        "migration_seconds": migration_seconds,
        "migration_parts": {
            "transfer_in": transfer_in_seconds,
            "compute": compute_seconds,
            "transfer_out": transfer_out_seconds,
        },
        "wall_seconds": time.perf_counter() - replicate_start,
    }


_WORKER: dict = {}


def _worker_init(cfg, selected, tensor, csr, kernel) -> None:
    _WORKER.update(
        {"cfg": cfg, "selected": selected, "tensor": tensor, "csr": csr, "kernel": kernel}
    )


def _replicate_task(args):
    strategy, seed = args
    worker = _WORKER
    return run_replicate(
        strategy,
        worker["cfg"],
        seed,
        worker["selected"],
        worker["tensor"],
        worker["csr"],
        worker["kernel"],
    )


def _timing_cell(timing: dict, strategy: str, prefix: str) -> str:
    entry = timing[strategy]
    return (
        f"{entry[f'{prefix}_mean']:.3f} "
        f"({entry[f'{prefix}_min']:.3f}-{entry[f'{prefix}_max']:.3f})"
    )


def _operator_table(operator_data: dict | None) -> str:
    if not operator_data:
        return (
            "<p><b>算子级一致性：</b>缺少数据，请先运行 "
            "<code>operator_consistency.py</code>。</p>"
        )
    rows = []
    for method, item in operator_data["comparisons"].items():
        ratio_ci = item["variance_ratio_median_ci95"]
        conservation = item["conservation_abs_error"]
        conservation_text = "n/a" if conservation is None else f"{conservation:.3g}"
        rows.append(
            "<tr>"
            f"<td>{method}</td>"
            f"<td>{item['mean_outside_3se_fraction']:.3%}</td>"
            f"<td>{item['mean_abs_rel_median']:.3%} / {item['mean_abs_rel_max']:.3%}</td>"
            f"<td>{item['variance_ratio_median']:.3f} "
            f"[{ratio_ci[0]:.3f}, {ratio_ci[1]:.3f}]</td>"
            f"<td>{item['lag_abs_max']:.3g} / {item['lag_abs_mean']:.3g}</td>"
            f"<td>{item['total_mean_candidate']:.1f} / {item['total_std_candidate']:.3g}</td>"
            f"<td>{conservation_text}</td>"
            f"<td>{item['negative_fraction_candidate']:.3%}</td>"
            "</tr>"
        )
    reference = operator_data.get("reference", "cpu")
    return f"""
<h3>算子级一致性（候选后端 vs {reference}）</h3>
<p>R = {operator_data['config']['reps']}；初始总量 = {operator_data['initial_total']:.1f}。
“均值 |Δ|&gt;3SE 比例”是 per-deme 均值差超过 3 个标准误的 deme 比例；“方差比”为候选/{reference}，
附中位数的 bootstrap 95% 置信区间；lag 列汇总 6 个平移的平均空间协方差差异。</p>
<table border="1" cellpadding="4" style="margin:auto;border-collapse:collapse">
<tr><th>候选后端</th><th>均值 |Δ|&gt;3SE 比例</th><th>均值相对差 中位/最大</th>
<th>方差比 中位 [95% CI]</th><th>lag 最大/平均 |Δ|</th><th>总量 均值/std</th>
<th>守恒 |Δ|</th><th>负值比例</th></tr>
{''.join(rows)}
</table>
"""


def _plot_consistency_heatmap(
    methods: tuple[str, ...],
    pairs: list[dict],
    self_split: dict,
    key: str,
    title: str,
    out: Path,
) -> None:
    n = len(methods)
    index = {method: i for i, method in enumerate(methods)}
    data = np.full((n, n), np.nan, dtype=np.float64)
    annotations = [["" for _ in range(n)] for _ in range(n)]
    for pair in pairs:
        i = index[pair["a"]]
        j = index[pair["b"]]
        row, col = max(i, j), min(i, j)
        value = pair[key]
        data[row, col] = value["observed"]
        annotations[row][col] = f"{value['observed']:.3g}\n(p={value['p']:.3f})"
    for i, method in enumerate(methods):
        item = self_split[method][key]
        if item is not None:
            data[i, i] = item["mean"]
            annotations[i][i] = f"self\n{item['mean']:.3g}"
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    visible = np.ma.masked_where(mask, data)
    finite = data[np.isfinite(data)]
    vmin = min(0.0, float(finite.min())) if finite.size else 0.0
    vmax = max(0.0, float(finite.max())) if finite.size else 1.0
    if vmax <= vmin:
        vmax = vmin + 1.0
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    image = ax.imshow(visible, cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(n))
    ax.set_xticklabels(methods, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(n))
    ax.set_yticklabels(methods)
    for i in range(n):
        for j in range(i + 1):
            if not np.isfinite(data[i, j]):
                continue
            rgba = image.cmap(image.norm(data[i, j]))
            luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            ax.text(
                j,
                i,
                annotations[i][j],
                ha="center",
                va="center",
                fontsize=8.2,
                color=("black" if luminance > 0.55 else "white"),
            )
    colorbar = fig.colorbar(image, ax=ax, label="distance (0 = no difference; larger = more different)")
    colorbar.ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _image_uri(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _full_model_section(
    full_model: dict,
    methods: tuple[str, ...],
    energy_png: Path | None,
    mmd_png: Path | None,
) -> str:
    if full_model.get("skipped"):
        return (
            "<h3>整模型两样本一致性</h3>"
            f"<p><b>已跳过：</b>{full_model.get('reason', '样本量不足')}。"
            "本配置只展示算子级结果与曲线/总量，不对多维分布做置换检验。</p>"
        )
    features = full_model["features"]
    reps_text = " / ".join(f"{method}: {reps}" for method, reps in full_model["reps"].items())
    parts = [
        "<h3>整模型两样本一致性</h3>",
        (
            f"<p>R = {reps_text}；保留特征 {features['n_kept_features']}"
            f"/{features['n_input_features']}（剔除近常数/饱和列）；"
            f"RBF 带宽 = {full_model['rbf_sigma']:.3g}；置换次数 999，"
            "self-split 20 次。Energy Distance 使用无偏 U 统计量，"
            "MMD² 使用无偏 RBF U 统计量（Unbiased U-statistic）。</p>"
        ),
        (
            "<p><b>怎么看：</b>两张热图都是下三角矩阵。下三角单元格是两策略的观测距离，"
            "括号内是置换 p 值；对角线是同一策略随机对半的 self-split 基线。"
            "颜色越深/数值越大，两组样本分布越远。p &gt; 0.05 表示“未检测到显著分布差异”，"
            "不等于分布完全相同；若观测距离与对角线基线接近，也更支持一致。"
            "在同分布原假设下，无偏 U 统计量的理论期望为 0；有限样本下可能出现接近 0 的微小负值，"
            "这已消除 self-split（半样本量）与跨策略对比（全样本量）之间的样本量期望偏差。</p>"
        ),
        (
            "<p><b>说明了什么：</b>Energy Distance 对均值、方差、协方差差异都敏感；"
            "MMD² 用 RBF 核刻画整体分布差异。两者应与算子级矩/lag 协方差、"
            "覆盖/前沿曲线一起判读，不能只看单个 p 值。</p>"
        ),
    ]
    heatmaps: list[str] = []
    if energy_png is not None and energy_png.exists():
        heatmaps.append(
            '<div style="flex:1 1 420px;min-width:360px;max-width:560px">'
            "<h4>Energy Distance（无偏 U；下三角：观测值/p；对角线：self-split）</h4>"
            f'<img style="width:100%;height:auto" '
            f'src="data:image/png;base64,{_image_uri(energy_png)}">'
            "</div>"
        )
    if mmd_png is not None and mmd_png.exists():
        heatmaps.append(
            '<div style="flex:1 1 420px;min-width:360px;max-width:560px">'
            "<h4>MMD²（无偏 U；下三角：观测值/p；对角线：self-split）</h4>"
            f'<img style="width:100%;height:auto" '
            f'src="data:image/png;base64,{_image_uri(mmd_png)}">'
            "</div>"
        )
    if heatmaps:
        parts.append(
            '<div style="display:flex;justify-content:center;gap:12px;'
            'flex-wrap:wrap;align-items:flex-start">'
            + "".join(heatmaps)
            + "</div>"
        )
    return "".join(parts)


def _html(
    frames: list[str],
    line_png: Path,
    title: str,
    timing: dict,
    methods: tuple[str, ...],
    operator_data: dict | None,
    full_model: dict,
    energy_png: Path | None,
    mmd_png: Path | None,
) -> str:
    line_uri = base64.b64encode(line_png.read_bytes()).decode("ascii")

    def _timing_cell(strategy: str, prefix: str) -> str:
        entry = timing[strategy]
        return (
            f"{entry[f'{prefix}_mean']:.3f} "
            f"({entry[f'{prefix}_min']:.3f}-{entry[f'{prefix}_max']:.3f})"
        )

    def _breakdown_cell(strategy: str) -> str:
        entry = timing[strategy]
        return (
            f"{entry['migration_transfer_in_seconds_per_replicate_mean']:.3f} / "
            f"{entry['migration_compute_seconds_per_replicate_mean']:.3f} / "
            f"{entry['migration_transfer_out_seconds_per_replicate_mean']:.3f}"
        )

    timing_rows = "".join(
        f"<tr><td>{s}</td>"
        f"<td>{_timing_cell(s, 'wall_seconds_per_replicate')}</td>"
        f"<td>{_timing_cell(s, 'migration_seconds_per_replicate')}</td>"
        f"<td>{_breakdown_cell(s)}</td>"
        f"<td>{timing[s].get('total_elapsed_seconds', 0.0):.3f}</td></tr>"
        for s in methods
        if s in timing
    )
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>{title}</title>
<style>body{{font-family:sans-serif;text-align:center;margin:8px}}img{{max-width:96vw}}#bar{{margin:6px}}input[type=range]{{width:60%}}</style>
</head><body>
<h3>{title}</h3>
<h4>每个策略的实际耗时（每个 replicate 为均值与 min-max；migration 是 wall 的子集；
in/compute/out 为 H2D/计算/D2H；total elapsed 是整个策略 batch 的实际墙钟时间，
不是多个 worker 时间之和）。这是原型对照，不代表 natal 编译版 CSR 的绝对性能。</h4>
<table border="1" cellpadding="4" style="margin:auto;border-collapse:collapse">
<tr><th>策略</th><th>wall 秒/replicate</th><th>migration 秒/replicate</th><th>in / compute / out（秒/replicate）</th><th>总实际耗时（秒）</th></tr>
{timing_rows}
</table>
{_operator_table(operator_data)}
{_full_model_section(full_model, methods, energy_png, mmd_png)}
<div id="bar"><button id="play">播放</button>
<input id="slider" type="range" min="0" max="{len(frames)-1}" value="0">
<span id="lbl">tick 0</span></div>
<img id="frame" src="data:image/png;base64,{frames[0]}">
<h3>选定 deme：drive 频率 / 非卵种群量 / 幼期比例（mean ± 1 SD）</h3>
<img src="data:image/png;base64,{line_uri}">
<script>
const frames=[{','.join(f'"{frame}"' for frame in frames)}];let i=0,timer=null;
const img=document.getElementById('frame'),sl=document.getElementById('slider'),lbl=document.getElementById('lbl');
function show(k){{i=k;img.src='data:image/png;base64,'+frames[i];sl.value=i;lbl.textContent='tick '+i;}}
sl.oninput=()=>show(+sl.value);
document.getElementById('play').onclick=function(){{if(timer){{clearInterval(timer);timer=null;this.textContent='播放';}}else{{this.textContent='暂停';timer=setInterval(()=>show((i+1)%frames.length),300);}}}};
</script></body></html>"""


def run_config(
    cfg: dict,
    jobs: int = 1,
    methods: tuple[str, ...] = STRATEGIES,
    operator_json: Path = OPERATOR_JSON,
) -> dict:
    """Run one playground configuration and write its artifacts."""
    rows = cols = cfg["arena"]
    kernel = reference.hex_gaussian(cfg["kernel_size"], cfg["avd"])
    csr = reference.build_csr(rows, cols, kernel) if "cpu" in methods else None
    tensor = core.homing_tensor()
    selected = core.select_demes(rows, cols)
    per_strategy: dict[str, dict[str, np.ndarray]] = {}
    timing: dict[str, dict] = {}
    operator_payload = (
        json.loads(operator_json.read_text(encoding="utf-8")) if operator_json.exists() else None
    )
    operator_data = (
        operator_payload.get("configs", {}).get(cfg["name"]) if operator_payload else None
    )
    n_planes = core.Z * core.S * (core.A - core.NEW_ADULT_AGE)
    if "gpu_stencil" in methods or "rust_stencil" in methods:
        _gpu_warmup(rows, cols, n_planes, kernel, methods)
    for strategy in methods:
        strategy_start = time.perf_counter()
        strategy_jobs = 1 if strategy in {"gpu_stencil", "rust_stencil"} else jobs
        if strategy_jobs > 1:
            with ProcessPoolExecutor(
                max_workers=strategy_jobs,
                initializer=_worker_init,
                initargs=(cfg, selected, tensor, csr, kernel),
            ) as pool:
                reps = list(
                    pool.map(
                        _replicate_task,
                        [(strategy, seed) for seed in range(cfg["reps"])],
                    )
                )
        else:
            reps = [
                run_replicate(strategy, cfg, seed, selected, tensor, csr, kernel)
                for seed in range(cfg["reps"])
            ]
        walls = np.asarray([r["wall_seconds"] for r in reps], dtype=np.float64)
        migrations = np.asarray([r["migration_seconds"] for r in reps], dtype=np.float64)
        transfer_in = np.asarray(
            [r["migration_parts"]["transfer_in"] for r in reps], dtype=np.float64
        )
        compute = np.asarray(
            [r["migration_parts"]["compute"] for r in reps], dtype=np.float64
        )
        transfer_out = np.asarray(
            [r["migration_parts"]["transfer_out"] for r in reps], dtype=np.float64
        )
        timing[strategy] = {
            "wall_seconds_per_replicate_mean": float(walls.mean()),
            "wall_seconds_per_replicate_median": float(np.median(walls)),
            "wall_seconds_per_replicate_min": float(walls.min()),
            "wall_seconds_per_replicate_max": float(walls.max()),
            "migration_seconds_per_replicate_mean": float(migrations.mean()),
            "migration_seconds_per_replicate_median": float(np.median(migrations)),
            "migration_seconds_per_replicate_min": float(migrations.min()),
            "migration_seconds_per_replicate_max": float(migrations.max()),
            "migration_transfer_in_seconds_per_replicate_mean": float(transfer_in.mean()),
            "migration_compute_seconds_per_replicate_mean": float(compute.mean()),
            "migration_transfer_out_seconds_per_replicate_mean": float(transfer_out.mean()),
            "migration_fraction_of_wall_mean": float((migrations / walls).mean()),
            "reps": cfg["reps"],
            "ticks": cfg["ticks"],
            "jobs": strategy_jobs,
            "total_elapsed_seconds": time.perf_counter() - strategy_start,
        }
        per_strategy[strategy] = {
            key: np.stack([r[key] for r in reps])
            for key in ("drive", "non_egg", "juvenile", "coverage", "front", "total", "fields")
        }

    mean = {
        strategy: {key: value.mean(axis=0) for key, value in per_strategy[strategy].items()}
        for strategy in methods
    }
    std = {
        strategy: {
            key: value.std(axis=0, ddof=1) if cfg["reps"] > 1 else np.zeros_like(value.mean(axis=0))
            for key, value in per_strategy[strategy].items()
        }
        for strategy in methods
    }

    out_dir = RESULTS / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    line_png = out_dir / "selected_demes.png"
    plotting.line_plot(
        mean,
        std,
        cfg["ticks"],
        selected,
        line_png,
        methods=methods,
        colors=COLORS,
    )

    mean_fields = {
        strategy: per_strategy[strategy]["fields"][: min(5, cfg["reps"])].mean(axis=0)
        for strategy in methods
    }
    frames = plotting.render_frames(
        mean_fields, rows, cols, cfg["name"], methods=methods
    )
    ticks = [
        max(1, cfg["ticks"] // 4),
        cfg["ticks"] // 2,
        3 * cfg["ticks"] // 4,
        cfg["ticks"],
    ]
    series_arrays = {
        f"{strategy}_{key}": per_strategy[strategy][key]
        for strategy in methods
        for key in ("drive", "total", "front")
    }
    try:
        full_model = consistency.full_model_consistency(
            series_arrays, methods, ticks, cfg["ticks"], seed=0
        )
    except ValueError as exc:
        full_model = {"skipped": True, "reason": str(exc)}
    energy_png: Path | None = None
    mmd_png: Path | None = None
    if not full_model.get("skipped"):
        energy_png = out_dir / "energy_distance_heatmap.png"
        mmd_png = out_dir / "mmd2_heatmap.png"
        _plot_consistency_heatmap(
            methods,
            full_model["pairs"],
            full_model["self_split"],
            "energy",
            "Energy Distance (unbiased U)",
            energy_png,
        )
        _plot_consistency_heatmap(
            methods,
            full_model["pairs"],
            full_model["self_split"],
            "mmd",
            "MMD^2 (unbiased U)",
            mmd_png,
        )

    html = HTML_DIR / f"compare_stencil_demo_{cfg['name']}.html"
    HTML_DIR.mkdir(parents=True, exist_ok=True)
    html.write_text(
        _html(
            frames,
            line_png,
            f"直接 stencil 随机迁移 demo：{cfg['name']} "
            f"({rows}x{cols}, k{cfg['kernel_size']}, avd={cfg['avd']:g}, "
            f"rate={cfg['migration_rate']:g}, R={cfg['reps']}; methods={'+'.join(methods)})",
            timing,
            methods,
            operator_data,
            full_model,
            energy_png,
            mmd_png,
        ),
        encoding="utf-8",
    )

    def summarize(array: np.ndarray) -> dict:
        return {
            "final_mean": float(array[..., -1].mean()),
            "final_std": float(array[..., -1].std(ddof=1)) if array.shape[0] > 1 else 0.0,
            "mean_over_time": float(array.mean()),
        }

    summary = {
        "config": cfg,
        "selected_demes": selected,
        "coverage": {
            strategy: {
                f"thr_{threshold:g}": {
                    "final_count_mean": float(per_strategy[strategy]["coverage"][:, -1, i].mean()),
                    "final_count_std": (
                        float(per_strategy[strategy]["coverage"][:, -1, i].std(ddof=1))
                        if cfg["reps"] > 1
                        else 0.0
                    ),
                }
                for i, threshold in enumerate(core.COVERS)
            }
            for strategy in methods
        },
        "front": {strategy: summarize(per_strategy[strategy]["front"]) for strategy in methods},
        "total": {strategy: summarize(per_strategy[strategy]["total"]) for strategy in methods},
        "drive_final_selected": {
            strategy: [float(mean[strategy]["drive"][-1, d]) for d in range(len(selected))]
            for strategy in methods
        },
        "timing": timing,
        "operator_consistency": operator_data,
        "full_model_consistency": full_model,
        "consistency_heatmaps": {
            "energy": energy_png.name if energy_png else None,
            "mmd": mmd_png.name if mmd_png else None,
        },
        "html": html.name,
        "line_plot": line_png.name,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(
        out_dir / "series.npz",
        **{
            f"{strategy}_{key}": per_strategy[strategy][key]
            for strategy in methods
            for key in ("drive", "non_egg", "juvenile", "coverage", "front", "total")
        },
        **{
            f"{strategy}_field_mean5": per_strategy[strategy]["fields"][
                : min(5, cfg["reps"])
            ].mean(axis=0)
            for strategy in methods
        },
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", default="small,large")
    parser.add_argument("--reps", type=int, default=0, help="override replicate count")
    parser.add_argument("--ticks", type=int, default=0, help="override tick count")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument(
        "--strategies",
        default="",
        help="comma-separated subset of cpu,gpu_stencil,rust_stencil; default is all",
    )
    parser.add_argument(
        "--operator-json",
        default="",
        help="operator-level consistency JSON; default depends on whether cpu is included",
    )
    parser.add_argument("--arena", type=int, default=0, help="override square arena size")
    parser.add_argument("--kernel-size", type=int, default=0, help="override kernel size")
    parser.add_argument("--avd", type=float, default=0.0, help="override mean dispersal")
    parser.add_argument(
        "--name", default="", help="rename the output config (e.g. large_ground)"
    )
    args = parser.parse_args()
    if args.strategies:
        methods = tuple(part.strip() for part in args.strategies.split(",") if part.strip())
    else:
        methods = STRATEGIES
    allowed = {"cpu", "gpu_stencil", "rust_stencil", "stencil"}
    if not methods or any(method not in allowed for method in methods):
        raise SystemExit(f"unsupported strategies: {methods}")
    if args.operator_json:
        operator_json = Path(args.operator_json)
    elif "cpu" in methods:
        operator_json = OPERATOR_JSON
    else:
        operator_json = HERE / "results" / "operator_consistency_gpu_only.json"
    wanted = set(args.configs.split(","))
    RESULTS.mkdir(parents=True, exist_ok=True)
    HTML_DIR.mkdir(parents=True, exist_ok=True)
    summaries = []
    for original in CONFIGS:
        if original["name"] not in wanted:
            continue
        cfg = dict(original)
        if args.reps > 0:
            cfg["reps"] = args.reps
        if args.ticks > 0:
            cfg["ticks"] = args.ticks
        if args.arena > 0:
            cfg["arena"] = args.arena
        if args.kernel_size > 0:
            cfg["kernel_size"] = args.kernel_size
        if args.avd > 0.0:
            cfg["avd"] = args.avd
        if args.name:
            cfg["name"] = args.name
        print(
            f"[run] {cfg['name']} reps={cfg['reps']} ticks={cfg['ticks']} "
            f"strategies={methods} ...",
            flush=True,
        )
        summaries.append(run_config(cfg, args.jobs, methods, operator_json))
    print(json.dumps(summaries, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
