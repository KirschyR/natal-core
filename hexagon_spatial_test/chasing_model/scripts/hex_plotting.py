"""Hex-grid plotting helpers for the chasing demos.

The functions were extracted from the retired ``compare_strategies_v3.py``.
Unlike the old module, the strategy list and colour map are explicit arguments
rather than mutable module globals.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402


def _hex_geometry(
    rows: int, cols: int, size: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return pointy-top hex vertices and bounds with edge-sharing centers.

    Axial coordinates ``(i, j)`` map to centers
    ``(sqrt(3) * size * (i + j / 2), 1.5 * size * j)``.  The previous spacing
    left centers too close by a factor ``sqrt(3)``, so the rendered hexagons
    overlapped instead of meeting along their edges.
    """
    sqrt3 = np.sqrt(3.0)
    vertices = np.empty((rows * cols, 6, 2))
    angles = np.deg2rad(np.arange(6) * 60.0 + 30.0)
    xmin = ymin = np.inf
    xmax = ymax = -np.inf
    k = 0
    for i in range(rows):
        for j in range(cols):
            cx = size * sqrt3 * (i + 0.5 * j)
            cy = size * 1.5 * j
            vertices[k, :, 0] = cx + size * np.cos(angles)
            vertices[k, :, 1] = cy + size * np.sin(angles)
            xmin = min(xmin, cx - 0.5 * sqrt3 * size)
            xmax = max(xmax, cx + 0.5 * sqrt3 * size)
            ymin = min(ymin, cy - size)
            ymax = max(ymax, cy + size)
            k += 1
    return vertices, np.array([xmin, xmax, ymin, ymax])


def render_frames(
    mean_fields: dict[str, np.ndarray],
    rows: int,
    cols: int,
    title: str,
    methods: tuple[str, ...] | None = None,
    cbar_label: str = "mean dd fraction",
    tick_labels: list[int] | None = None,
    vmin: float = 0.0,
    vmax: float = 1.0,
    cmap: str = "viridis",
) -> list[str]:
    """Return base64 PNG frames for the per-tick mean fields."""
    methods = tuple(mean_fields) if methods is None else tuple(methods)
    n_frames = next(iter(mean_fields.values())).shape[0]
    labels = list(range(n_frames)) if tick_labels is None else list(tick_labels)
    if len(labels) != n_frames:
        raise ValueError("tick_labels must match the number of frames")
    vertices, bounds = _hex_geometry(rows, cols)
    xmin, xmax, ymin, ymax = bounds
    frames: list[str] = []
    for index, tick in enumerate(labels):
        fig, axes = plt.subplots(
            1, len(methods), figsize=(5.0 * len(methods), 4.8), dpi=90
        )
        axes_list = np.atleast_1d(axes).ravel()
        for ax, strategy in zip(axes_list, methods):
            coll = PolyCollection(
                vertices,
                array=mean_fields[strategy][index].ravel(),
                cmap=cmap,
                clim=(vmin, vmax),
                rasterized=True,
            )
            ax.add_collection(coll)
            ax.set_xlim(xmin - 0.8, xmax + 0.8)
            ax.set_ylim(ymin - 0.8, ymax + 0.8)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title(strategy)
        fig.colorbar(
            ScalarMappable(norm=Normalize(vmin, vmax), cmap=cmap),
            ax=list(axes_list),
            fraction=0.03,
            pad=0.03,
            label=cbar_label,
        )
        fig.suptitle(f"{title}\ntick = {tick}", fontsize=9)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        frames.append(base64.b64encode(buf.getvalue()).decode("ascii"))
    return frames


def render_metric_grid_frames(
    metric_fields: dict[str, dict[str, np.ndarray]],
    rows: int,
    cols: int,
    title: str,
    methods: tuple[str, ...],
    metric_order: tuple[str, ...],
    metric_labels: dict[str, str],
    cmaps: dict[str, str],
    ranges: dict[str, tuple[float, float]],
    tick_labels: list[int] | None = None,
    dpi: int = 60,
    image_format: str = "jpeg",
    quality: int = 80,
) -> list[str]:
    """Render one composite image per tick: metric rows x backend columns."""
    n_frames = next(iter(metric_fields[metric_order[0]].values())).shape[0]
    labels = list(range(n_frames)) if tick_labels is None else list(tick_labels)
    if len(labels) != n_frames:
        raise ValueError("tick_labels must match the number of frames")
    vertices, bounds = _hex_geometry(rows, cols)
    xmin, xmax, ymin, ymax = bounds
    frames: list[str] = []
    for index, tick in enumerate(labels):
        nrows = len(metric_order)
        ncols = len(methods)
        fig, axes = plt.subplots(
            nrows,
            ncols + 1,
            figsize=(3.0 * ncols + 0.35, 2.8 * nrows),
            dpi=dpi,
            squeeze=False,
            gridspec_kw={"width_ratios": [1.0] * ncols + [0.06]},
        )
        for row, metric in enumerate(metric_order):
            vmin, vmax = ranges[metric]
            cmap = cmaps[metric]
            for col, method in enumerate(methods):
                ax = axes[row, col]
                coll = PolyCollection(
                    vertices,
                    array=metric_fields[metric][method][index].ravel(),
                    cmap=cmap,
                    clim=(vmin, vmax),
                    rasterized=True,
                )
                ax.add_collection(coll)
                ax.set_xlim(xmin - 0.8, xmax + 0.8)
                ax.set_ylim(ymin - 0.8, ymax + 0.8)
                ax.set_aspect("equal")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if row == 0:
                    ax.set_title(method, fontsize=9)
                if col == 0:
                    ax.set_ylabel(metric_labels[metric], fontsize=7)
            cax = axes[row, ncols]
            cbar = fig.colorbar(
                ScalarMappable(norm=Normalize(vmin, vmax), cmap=cmap),
                cax=cax,
            )
            cbar.ax.tick_params(labelsize=6, length=2, pad=1)
        fig.suptitle(f"{title}\ntick = {tick}", fontsize=9)
        fig.subplots_adjust(
            left=0.16,
            right=0.98,
            top=0.93,
            bottom=0.02,
            wspace=0.05,
            hspace=0.12,
        )
        buf = io.BytesIO()
        save_kwargs = {"pil_kwargs": {"quality": quality}} if image_format == "jpeg" else {}
        fig.savefig(buf, format=image_format, bbox_inches="tight", **save_kwargs)
        plt.close(fig)
        frames.append(base64.b64encode(buf.getvalue()).decode("ascii"))
    return frames


def line_plot(
    mean: dict,
    std: dict,
    ticks: int,
    selected: list[tuple[int, int]],
    out: Path,
    methods: tuple[str, ...] | None = None,
    colors: dict[str, str] | None = None,
) -> None:
    """Write the selected-deme mean +/- SD panels."""
    methods = tuple(mean) if methods is None else tuple(methods)
    if colors is None:
        colors = {method: f"C{index}" for index, method in enumerate(methods)}
    n_deme = len(selected)
    fig, axes = plt.subplots(n_deme, 3, figsize=(15, 3.2 * n_deme), sharex=True)
    t = np.arange(ticks + 1)
    names = ("drive fraction", "non-egg population", "juvenile fraction")
    keys = ("drive", "non_egg", "juvenile")
    for d in range(n_deme):
        for c, (key, name) in enumerate(zip(keys, names)):
            ax = axes[d, c]
            for strategy in methods:
                m = mean[strategy][key][:, d]
                s = std[strategy][key][:, d]
                ax.plot(t, m, color=colors[strategy], label=strategy, lw=1.0)
                ax.fill_between(
                    t, m - s, m + s, color=colors[strategy], alpha=0.22
                )
            ax.grid(alpha=0.3)
            if d == 0:
                ax.set_title(name)
            if c == 0:
                ax.set_ylabel(f"deme {selected[d]}")
            if d == n_deme - 1:
                ax.set_xlabel("tick")
            if d == 0 and c == 0:
                ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
