"""Publication-style (IEEE-like) figures of simulation results.

All functions return a :class:`matplotlib.figure.Figure`; :func:`save_all_plots`
writes the full set to disk. Works for any number of classes.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=False)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.figure import Figure

from .simulation import SimulationResult

__all__ = [
    "class_colors",
    "plot_class_profile",
    "plot_energy_share",
    "plot_peak_contribution",
    "plot_stacked_average_day",
    "plot_total_profile",
    "save_all_plots",
]

_SERIF_PREFERENCE = ("Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif")
LOAD_COLOR = "#2166AC"
SESSION_COLOR = "#D6604D"


@lru_cache(maxsize=1)
def _serif_font() -> str:
    """First installed serif font (avoids matplotlib 'font not found' warnings)."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    return next((f for f in _SERIF_PREFERENCE if f in installed), "serif")


@contextmanager
def ieee_style() -> Iterator[None]:
    with plt.rc_context(
        {
            "font.family": _serif_font(),
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7,
            "lines.linewidth": 0.9,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.5,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "svg.fonttype": "none",
        }
    ):
        yield


def class_colors(names: list[str]) -> dict[str, tuple]:
    """Stable, distinguishable colours for any number of classes."""
    cmap = plt.get_cmap("tab10" if len(names) <= 10 else "tab20")
    return {name: cmap(i % cmap.N) for i, name in enumerate(names)}


def _days_axis(index: pd.DatetimeIndex) -> np.ndarray:
    return (index - index[0]).total_seconds().to_numpy() / 86400.0


def average_day(df: pd.DataFrame) -> pd.DataFrame:
    """Mean over all simulated days for each time of day; index is hour of day."""
    tod = df.index.hour + df.index.minute / 60.0
    return df.groupby(tod).mean()


def plot_total_profile(result: SimulationResult) -> Figure:
    load = result.load_kw
    with ieee_style():
        fig, ax = plt.subplots(figsize=(7, 2.4))
        ax.plot(_days_axis(load.index), load["total_kw"] / 1000.0, color=LOAD_COLOR)
        ax.set_xlabel("Day")
        ax.set_ylabel("Total load (MW)")
        ax.set_xlim(0, result.config.simulation.days)
        ax.set_title(f"{result.config.name}: aggregate EV charging load ({result.config.simulation.charging_strategy})")
        fig.tight_layout()
    return fig


def plot_class_profile(result: SimulationResult, name: str) -> Figure:
    """Full-horizon and average-day load for one class, with connected vehicles."""
    load, occ = result.load_kw[name], result.occupancy[name]
    days = _days_axis(load.index)
    avg_load = average_day(load.to_frame())[name]
    avg_occ = average_day(occ.to_frame())[name]
    with ieee_style():
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(7, 2.5))
        fig.suptitle(name, fontweight="bold")
        panels = (
            (ax_l, days, load.to_numpy(), occ.to_numpy(), "Day", (0, result.config.simulation.days), "Full horizon"),
            (
                ax_r,
                avg_load.index.to_numpy(),
                avg_load.to_numpy(),
                avg_occ.to_numpy(),
                "Hour of day",
                (0, 24),
                "Average day",
            ),
        )
        for ax, x, y, n, xlabel, xlim, title in panels:
            ax.plot(x, y, color=LOAD_COLOR)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Load (kW)", color=LOAD_COLOR)
            ax.tick_params(axis="y", labelcolor=LOAD_COLOR)
            ax.set_xlim(*xlim)
            ax.set_title(title)
            twin = ax.twinx()
            twin.plot(x, n, color=SESSION_COLOR, linestyle="--")
            twin.set_ylabel("Connected EVs", color=SESSION_COLOR)
            twin.tick_params(axis="y", labelcolor=SESSION_COLOR)
            twin.grid(False)
        ax_r.set_xticks([0, 6, 12, 18, 24])
        handles = [
            plt.Line2D([0], [0], color=LOAD_COLOR, label="Charging load (kW)"),
            plt.Line2D([0], [0], color=SESSION_COLOR, linestyle="--", label="Connected EVs"),
        ]
        fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.06))
        fig.tight_layout()
    return fig


def plot_stacked_average_day(result: SimulationResult) -> Figure:
    names = result.class_names
    avg = average_day(result.load_kw[names]) / 1000.0
    colors = class_colors(names)
    with ieee_style():
        fig, ax = plt.subplots(figsize=(7, 2.8))
        ax.stackplot(
            avg.index.to_numpy(), [avg[n].to_numpy() for n in names], labels=names, colors=[colors[n] for n in names]
        )
        ax.set_xlim(0, 24)
        ax.set_xticks(range(0, 25, 3))
        ax.set_xlabel("Hour of day")
        ax.set_ylabel("Load (MW)")
        ax.set_title("Average-day load by EV class")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
        fig.tight_layout()
    return fig


def _bar_with_shares(series: pd.Series, xlabel: str, title: str, color: str) -> Figure:
    series = series.sort_values()
    total = series.sum()
    with ieee_style():
        fig, ax = plt.subplots(figsize=(3.5, 0.6 + 0.22 * len(series)))
        bars = ax.barh(series.index, series.to_numpy(), color=color)
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        xmax = series.max() if len(series) else 1.0
        for bar, value in zip(bars, series.to_numpy()):
            pct = 100.0 * value / total if total > 0 else 0.0
            ax.text(
                bar.get_width() + 0.01 * xmax,
                bar.get_y() + bar.get_height() / 2,
                f"{pct:.1f}%",
                va="center",
                fontsize=7,
            )
        ax.set_xlim(0, xmax * 1.18 if xmax > 0 else 1.0)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        fig.tight_layout()
    return fig


def plot_peak_contribution(result: SimulationResult) -> Figure:
    load = result.load_kw
    peak_time = load["total_kw"].idxmax()
    return _bar_with_shares(
        load.loc[peak_time, result.class_names] / 1000.0,
        "Load at system peak (MW)",
        f"Contribution to peak ({peak_time:%a %H:%M})",
        LOAD_COLOR,
    )


def plot_energy_share(result: SimulationResult) -> Figure:
    energy = result.load_kw[result.class_names].sum() * result.config.simulation.dt_h / 1000.0
    return _bar_with_shares(energy, "Energy (MWh)", "Energy by EV class", "#4DAF4A")


def save_all_plots(result: SimulationResult, out_dir: str | Path, fmt: str = "svg") -> list[Path]:
    """Write every figure to ``out_dir`` and return the paths."""
    out_dir = Path(out_dir)
    (out_dir / "classes").mkdir(parents=True, exist_ok=True)
    figures: list[tuple[Path, Figure]] = [
        (out_dir / f"total_load.{fmt}", plot_total_profile(result)),
        (out_dir / f"stacked_average_day.{fmt}", plot_stacked_average_day(result)),
        (out_dir / f"peak_contribution.{fmt}", plot_peak_contribution(result)),
        (out_dir / f"energy_share.{fmt}", plot_energy_share(result)),
    ]
    for cls in result.config.classes:
        figures.append((out_dir / "classes" / f"{cls.slug}.{fmt}", plot_class_profile(result, cls.name)))
    paths = []
    for path, fig in figures:
        with ieee_style():
            fig.savefig(path)
        plt.close(fig)
        paths.append(path)
    return paths
