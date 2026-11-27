"""Writing simulation results to disk."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import yaml

from .connectivity import save_class_npz
from .simulation import SimulationResult

__all__ = ["write_results"]

log = logging.getLogger(__name__)


def _write_table(df: pd.DataFrame, path_stem: Path, formats: tuple[str, ...], index: bool) -> list[Path]:
    written = []
    for fmt in formats:
        path = path_stem.with_suffix(f".{fmt}")
        if fmt == "csv":
            df.to_csv(path, index=index)
        elif fmt == "parquet":
            try:
                df.to_parquet(path, index=index)
            except ImportError as exc:
                raise ImportError("Parquet output needs pyarrow: pip install 'airport-ev-sim[parquet]'") from exc
        else:  # pragma: no cover - guarded by config validation
            raise ValueError(f"unsupported format {fmt!r}")
        written.append(path)
    return written


def write_results(result: SimulationResult, out_dir: str | Path, *, plots: bool | None = None) -> list[Path]:
    """Write all configured outputs to ``out_dir``; returns the written paths.

    Layout::

        out_dir/
          summary.json            key figures per class and overall
          config_resolved.yaml    fully expanded config, re-runnable
          sessions.{csv,parquet}  one row per charging session
          load_kw.{csv,parquet}   average kW per time step, per class + total
          occupancy.{csv,parquet} connected vehicles per time step
          connectivity/<class>.npz
          plots/*.svg
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = result.config.outputs
    written: list[Path] = []

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(result.summary(), indent=2), encoding="utf-8")
    written.append(summary_path)

    resolved = result.config.to_dict()
    resolved["simulation"]["seed"] = result.seed
    config_path = out_dir / "config_resolved.yaml"
    config_path.write_text(yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True), encoding="utf-8")
    written.append(config_path)

    written += _write_table(result.sessions, out_dir / "sessions", cfg.formats, index=False)
    written += _write_table(result.load_kw, out_dir / "load_kw", cfg.formats, index=True)
    written += _write_table(result.occupancy, out_dir / "occupancy", cfg.formats, index=True)

    if cfg.connectivity:
        sim = result.config.simulation
        for cls in result.config.classes:
            sessions = result.sessions[result.sessions["class"] == cls.name]
            written.append(save_class_npz(out_dir / "connectivity" / f"{cls.slug}.npz", sessions, sim))

    if cfg.plots if plots is None else plots:
        from .plotting import save_all_plots  # imported lazily: matplotlib is slow to import

        written += save_all_plots(result, out_dir / "plots", cfg.plot_format)

    log.info("wrote %d files to %s", len(written), out_dir)
    return written
