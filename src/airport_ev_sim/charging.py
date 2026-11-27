"""Charging strategies and aggregation of sessions into load profiles.

Every strategy charges a session at constant power over one interval:

* ``uncontrolled`` - full power from arrival until the energy is delivered.
* ``delayed``      - full power, finishing exactly at departure.
* ``average_rate`` - the lowest constant power that delivers the energy over
  the whole dwell time.

Energy is integrated exactly over each time step (partial steps included),
so ``sum(load_kw) * dt_h`` equals the delivered energy inside the horizon.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CHARGING_STRATEGIES, SimulationConfig

__all__ = ["charging_windows", "interval_energy", "load_profile", "occupancy_profile"]


def charging_windows(sessions: pd.DataFrame, strategy: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(start_h, end_h, power_kw)`` of each session's charging interval."""
    if strategy not in CHARGING_STRATEGIES:
        raise ValueError(f"unknown charging strategy '{strategy}'; available: {list(CHARGING_STRATEGIES)}")
    arrival = sessions["arrival_h"].to_numpy(dtype=float)
    departure = sessions["departure_h"].to_numpy(dtype=float)
    energy = sessions["energy_delivered_kwh"].to_numpy(dtype=float)
    power = sessions["power_kw"].to_numpy(dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        duration = np.where(power > 0, energy / power, 0.0)
    duration = np.minimum(duration, departure - arrival)  # guards against rounding

    if strategy == "uncontrolled":
        return arrival, arrival + duration, power
    if strategy == "delayed":
        return departure - duration, departure, power
    dwell = departure - arrival
    with np.errstate(divide="ignore", invalid="ignore"):
        avg_power = np.where(dwell > 0, energy / dwell, 0.0)
    return arrival, departure, avg_power


def interval_energy(
    start_h: np.ndarray, end_h: np.ndarray, power_kw: np.ndarray, dt_h: float, n_steps: int
) -> np.ndarray:
    """Energy (kWh) delivered in each of ``n_steps`` steps of length ``dt_h``.

    Each interval ``[start_h, end_h)`` at constant ``power_kw`` contributes in
    proportion to its overlap with each step. Times are hours from the start of
    the horizon; parts outside ``[0, n_steps * dt_h)`` are ignored.
    """
    horizon = n_steps * dt_h
    s = np.clip(np.asarray(start_h, dtype=float), 0.0, horizon)
    e = np.clip(np.asarray(end_h, dtype=float), 0.0, horizon)
    p = np.asarray(power_kw, dtype=float)
    active = (e > s) & (p > 0)
    s, e, p = s[active], e[active], p[active]

    size = n_steps + 2
    si = np.minimum((s // dt_h).astype(np.int64), n_steps)
    ei = np.minimum((e // dt_h).astype(np.int64), n_steps)

    same = si == ei
    energy = np.zeros(size, dtype=float)
    energy += np.bincount(si[same], weights=p[same] * (e[same] - s[same]), minlength=size)

    m = ~same
    si, ei, s, e, p = si[m], ei[m], s[m], e[m], p[m]
    energy += np.bincount(si, weights=p * ((si + 1) * dt_h - s), minlength=size)  # first partial step
    energy += np.bincount(ei, weights=p * (e - ei * dt_h), minlength=size)  # last partial step
    full = np.zeros(size, dtype=float)
    full += np.bincount(si + 1, weights=p * dt_h, minlength=size)
    full -= np.bincount(ei, weights=p * dt_h, minlength=size)
    energy += np.cumsum(full)  # full steps strictly between the two
    return energy[:n_steps]


def load_profile(sessions: pd.DataFrame, sim: SimulationConfig, class_names: list[str]) -> pd.DataFrame:
    """Average power (kW) per time step, one column per class plus ``total_kw``."""
    start, end, power = charging_windows(sessions, sim.charging_strategy)
    classes = sessions["class"].to_numpy()
    data = {}
    for name in class_names:
        mask = classes == name
        data[name] = interval_energy(start[mask], end[mask], power[mask], sim.dt_h, sim.n_steps) / sim.dt_h
    profile = pd.DataFrame(data, index=sim.time_index())
    profile.insert(0, "total_kw", profile.sum(axis=1))
    return profile


def occupancy_profile(sessions: pd.DataFrame, sim: SimulationConfig, class_names: list[str]) -> pd.DataFrame:
    """Number of connected vehicles at the start of each step, per class plus ``total``.

    A vehicle counts at step time *t* when ``arrival <= t < departure`` - the
    same convention as the connectivity matrices.
    """
    first, last = step_bounds(
        sessions["arrival_h"].to_numpy(), sessions["departure_h"].to_numpy(), sim.dt_h, sim.n_steps
    )
    classes = sessions["class"].to_numpy()
    data = {}
    for name in class_names:
        mask = classes == name
        diff = np.bincount(first[mask], minlength=sim.n_steps + 1) - np.bincount(last[mask], minlength=sim.n_steps + 1)
        data[name] = np.cumsum(diff)[: sim.n_steps]
    occupancy = pd.DataFrame(data, index=sim.time_index())
    occupancy.insert(0, "total", occupancy.sum(axis=1))
    return occupancy


def step_bounds(
    arrival_h: np.ndarray, departure_h: np.ndarray, dt_h: float, n_steps: int
) -> tuple[np.ndarray, np.ndarray]:
    """First step index with ``t >= arrival`` and first with ``t >= departure``, clipped to ``[0, n_steps]``."""
    first = np.clip(np.ceil(np.round(arrival_h / dt_h, 9)), 0, n_steps).astype(np.int64)
    last = np.clip(np.ceil(np.round(departure_h / dt_h, 9)), 0, n_steps).astype(np.int64)
    return first, np.maximum(first, last)
