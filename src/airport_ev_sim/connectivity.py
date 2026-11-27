"""Binary plug-in (connectivity) matrices for downstream charging optimisation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .charging import step_bounds
from .config import SimulationConfig

__all__ = ["connectivity_matrix", "save_class_npz"]

_CHUNK = 50_000


def connectivity_matrix(arrival_h: np.ndarray, departure_h: np.ndarray, sim: SimulationConfig) -> np.ndarray:
    """Boolean matrix ``(n_sessions, n_steps)``; True when connected at the step start.

    Uses the half-open convention ``arrival <= t < departure``, identical to
    :func:`airport_ev_sim.charging.occupancy_profile`, so column sums equal the
    occupancy profile. Built in row chunks to bound temporary memory.
    """
    first, last = step_bounds(
        np.asarray(arrival_h, dtype=float), np.asarray(departure_h, dtype=float), sim.dt_h, sim.n_steps
    )
    steps = np.arange(sim.n_steps)
    out = np.empty((first.size, sim.n_steps), dtype=bool)
    for lo in range(0, first.size, _CHUNK):
        hi = lo + _CHUNK
        out[lo:hi] = (first[lo:hi, None] <= steps) & (steps < last[lo:hi, None])
    return out


def save_class_npz(path: str | Path, sessions: pd.DataFrame, sim: SimulationConfig) -> Path:
    """Write one class's sessions and connectivity matrix to a compressed ``.npz``.

    Arrays (row *i* always refers to the same session):

    ``connected``            bool  (n_sessions, n_steps)
    ``session_id``           str   (n_sessions,)
    ``arrival_h``/``departure_h``/``dwell_h``   hours relative to the horizon start
    ``arrival_soc``/``target_soc``              0-1
    ``battery_kwh``/``power_kw``/``energy_requested_kwh``/``energy_delivered_kwh``
    ``arrival_ts_ns``/``departure_ts_ns``      int64 nanoseconds since the Unix epoch
    ``time_epoch_s``         int64 (n_steps,) step start times, seconds since the epoch
    ``dt_h``                 float, step length in hours
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrival = sessions["arrival_h"].to_numpy(dtype=float)
    departure = sessions["departure_h"].to_numpy(dtype=float)
    times = sim.time_index()
    np.savez_compressed(
        path,
        connected=connectivity_matrix(arrival, departure, sim),
        session_id=sessions["session_id"].to_numpy(dtype=str),
        arrival_h=arrival.astype(np.float64),
        departure_h=departure.astype(np.float64),
        dwell_h=sessions["dwell_h"].to_numpy(dtype=np.float64),
        arrival_soc=sessions["arrival_soc"].to_numpy(dtype=np.float64),
        target_soc=sessions["target_soc"].to_numpy(dtype=np.float64),
        battery_kwh=sessions["battery_kwh"].to_numpy(dtype=np.float64),
        power_kw=sessions["power_kw"].to_numpy(dtype=np.float64),
        energy_requested_kwh=sessions["energy_requested_kwh"].to_numpy(dtype=np.float64),
        energy_delivered_kwh=sessions["energy_delivered_kwh"].to_numpy(dtype=np.float64),
        arrival_ts_ns=sessions["arrival_time"].to_numpy(dtype="datetime64[ns]").astype(np.int64),
        departure_ts_ns=sessions["departure_time"].to_numpy(dtype="datetime64[ns]").astype(np.int64),
        time_epoch_s=times.to_numpy(dtype="datetime64[s]").astype(np.int64),
        dt_h=np.float64(sim.dt_h),
    )
    return path
