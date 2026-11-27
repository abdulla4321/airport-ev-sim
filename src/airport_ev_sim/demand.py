"""Daily session demand and charger capacity per class."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import ClassConfig, Config

__all__ = ["ClassDemand", "class_demand", "demand_table"]


@dataclass(frozen=True)
class ClassDemand:
    """Expected demand for one class.

    ``ev_vehicles_per_day`` is the mean number of distinct EVs arriving per day;
    ``sessions_per_day`` multiplies it by ``sessions_per_vehicle`` (fleets that
    plug in several times a day). ``capacity`` is the maximum number of
    simultaneously connected vehicles, or ``None`` for no limit.
    """

    name: str
    ev_vehicles_per_day: float
    sessions_per_day: float
    capacity: int | None
    mean_dwell_h: float


def _share_total(config: Config) -> float:
    return sum(c.share or 0.0 for c in config.classes if c.daily_vehicles is None)


def class_demand(config: Config, cls: ClassConfig) -> ClassDemand:
    d = config.demand
    mean_dwell = cls.dwell.mean()
    if mean_dwell <= 0:
        raise ValueError(f"class '{cls.name}': mean dwell time must be > 0, got {mean_dwell}")

    if cls.daily_vehicles is not None:
        ev_per_day = cls.daily_vehicles
    elif d.mode == "traffic":
        share = cls.share or 0.0
        if d.normalize_shares:
            share /= _share_total(config)
        ev_per_day = d.vehicles_per_day * d.ev_share * share  # type: ignore[operator]
    else:
        ev_per_day = cls.stalls * d.ev_fraction  # type: ignore[operator]
        if cls.utilization is not None:
            # short stays: a charger busy a fraction u of the day serves u * 24 h / stay cars (Little's law)
            ev_per_day *= cls.utilization * 24.0 / mean_dwell
        elif d.scale_by_dwell:
            # a stall occupied for several days cannot take a new car every day
            ev_per_day *= min(1.0, 24.0 / mean_dwell)

    if cls.chargers is not None:
        capacity: int | None = cls.chargers
    elif d.mode == "stalls" and cls.stalls is not None:
        capacity = max(1, math.floor(cls.stalls * d.ev_fraction))  # type: ignore[operator]
    else:
        capacity = None

    return ClassDemand(
        name=cls.name,
        ev_vehicles_per_day=float(ev_per_day),
        sessions_per_day=float(ev_per_day * cls.sessions_per_vehicle),
        capacity=capacity,
        mean_dwell_h=float(mean_dwell),
    )


def demand_table(config: Config) -> list[ClassDemand]:
    """Demand for every class, in config order."""
    return [class_demand(config, c) for c in config.classes]
