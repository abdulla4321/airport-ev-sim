"""Monte Carlo generation of charging sessions."""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import ClassConfig, Config
from .demand import ClassDemand

__all__ = ["SESSION_COLUMNS", "ClassSessions", "enforce_capacity", "generate_class_sessions", "session_power_kw"]

SESSION_COLUMNS = [
    "session_id",
    "class",
    "day",
    "vehicle_model",
    "charger_type",
    "arrival_time",
    "departure_time",
    "arrival_h",
    "departure_h",
    "dwell_h",
    "arrival_soc",
    "target_soc",
    "final_soc",
    "battery_kwh",
    "power_kw",
    "energy_requested_kwh",
    "energy_delivered_kwh",
]


@dataclass(frozen=True)
class ClassSessions:
    sessions: pd.DataFrame
    attempted: int  # candidate sessions arriving inside the reported horizon
    rejected: int  # of those, turned away because every charger was busy


def session_power_kw(charger_type: str, charger_max_kw: float, ac_kw: np.ndarray, dc_kw: np.ndarray) -> np.ndarray:
    """Charging power of each session: the lower of vehicle and charger limits.

    At a DC charger a vehicle without DC capability (``dc_kw == 0``) falls
    back to its AC limit.
    """
    if charger_type == "DC":
        vehicle_limit = np.where(dc_kw > 0, dc_kw, ac_kw)
    else:
        vehicle_limit = ac_kw
    return np.minimum(vehicle_limit, charger_max_kw)


def enforce_capacity(arrival_h: np.ndarray, departure_h: np.ndarray, capacity: int | None) -> np.ndarray:
    """First-come-first-served admission with at most ``capacity`` vehicles connected.

    ``arrival_h`` must be sorted. A charger freed at time *t* can be used by a
    vehicle arriving at *t* (sessions occupy the half-open interval
    ``[arrival, departure)``). Returns a boolean mask of admitted sessions.
    """
    n = arrival_h.size
    if capacity is None:
        return np.ones(n, dtype=bool)
    accepted = np.zeros(n, dtype=bool)
    if capacity <= 0:
        return accepted
    busy: list[float] = []  # min-heap of departure times of connected vehicles
    for i, (arr, dep) in enumerate(zip(arrival_h.tolist(), departure_h.tolist())):
        while busy and busy[0] <= arr:
            heapq.heappop(busy)
        if len(busy) < capacity:
            heapq.heappush(busy, dep)
            accepted[i] = True
    return accepted


def generate_class_sessions(
    config: Config, cls: ClassConfig, demand: ClassDemand, rng: np.random.Generator
) -> ClassSessions:
    """Sample all sessions of one class over warm-up + simulated days."""
    sim = config.simulation
    mix = config.vehicle_mixes[cls.vehicles]

    day_offsets = np.arange(-sim.warmup_days, sim.days)
    if config.demand.daily_variation == "poisson":
        counts = rng.poisson(demand.sessions_per_day, size=day_offsets.size)
    else:
        counts = np.full(day_offsets.size, round(demand.sessions_per_day))
    n = int(counts.sum())

    day = np.repeat(day_offsets, counts)
    arrival_h = day * 24.0 + cls.arrival.sample(rng, n)
    dwell_h = cls.dwell.sample(rng, n)
    if n and np.any(dwell_h <= 0):
        raise ValueError(
            f"class '{cls.name}': dwell distribution produced non-positive durations; "
            "set a positive lower bound ('low')"
        )
    arrival_soc = np.clip(cls.arrival_soc.sample(rng, n), sim.arrival_soc_min, sim.arrival_soc_max)
    vehicle = mix.sample(rng, n)

    order = np.argsort(arrival_h, kind="stable")
    day, arrival_h, dwell_h, arrival_soc, vehicle = (a[order] for a in (day, arrival_h, dwell_h, arrival_soc, vehicle))
    departure_h = arrival_h + dwell_h

    in_horizon = (arrival_h >= 0) & (arrival_h < sim.horizon_h)
    admitted = enforce_capacity(arrival_h, departure_h, demand.capacity)
    attempted = int(in_horizon.sum())
    rejected = int((in_horizon & ~admitted).sum())

    # keep admitted sessions that are connected at some point of the horizon
    keep = admitted & (departure_h > 0) & (arrival_h < sim.horizon_h)
    day, arrival_h, departure_h, dwell_h, arrival_soc, vehicle = (
        a[keep] for a in (day, arrival_h, departure_h, dwell_h, arrival_soc, vehicle)
    )

    battery = mix.battery_kwh[vehicle]
    power = session_power_kw(cls.charger.type, cls.charger.max_kw, mix.ac_kw[vehicle], mix.dc_kw[vehicle])
    target = sim.target_soc if cls.target_soc is None else cls.target_soc
    requested = np.maximum(0.0, (target - arrival_soc) * battery)
    delivered = np.minimum(requested, power * dwell_h)

    start = sim.start
    frame = pd.DataFrame(
        {
            "session_id": [f"{cls.slug}-{i:07d}" for i in range(arrival_h.size)],
            "class": cls.name,
            "day": day + 1,
            "vehicle_model": np.asarray(mix.models, dtype=object)[vehicle] if arrival_h.size else [],
            "charger_type": cls.charger.type,
            "arrival_time": start + pd.to_timedelta(arrival_h, unit="h"),
            "departure_time": start + pd.to_timedelta(departure_h, unit="h"),
            "arrival_h": arrival_h,
            "departure_h": departure_h,
            "dwell_h": dwell_h,
            "arrival_soc": arrival_soc,
            "target_soc": float(target),
            "final_soc": arrival_soc + delivered / battery,
            "battery_kwh": battery,
            "power_kw": power,
            "energy_requested_kwh": requested,
            "energy_delivered_kwh": delivered,
        },
        columns=SESSION_COLUMNS,
    )
    return ClassSessions(sessions=frame, attempted=attempted, rejected=rejected)
