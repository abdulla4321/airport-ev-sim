"""End-to-end simulation: config -> sessions -> load and occupancy profiles."""

from __future__ import annotations

import logging
import zlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from . import __version__
from .charging import load_profile, occupancy_profile
from .config import Config
from .demand import ClassDemand, demand_table
from .sessions import SESSION_COLUMNS, generate_class_sessions

__all__ = ["SimulationResult", "class_rng", "run_simulation"]

log = logging.getLogger(__name__)


def class_rng(entropy: int, class_name: str) -> np.random.Generator:
    """Independent random stream per class.

    Seeding from the class *name* means adding, removing or reordering other
    classes never changes the sessions sampled for this one.
    """
    return np.random.default_rng(np.random.SeedSequence([entropy, zlib.crc32(class_name.encode("utf-8"))]))


@dataclass
class SimulationResult:
    config: Config
    sessions: pd.DataFrame
    load_kw: pd.DataFrame
    occupancy: pd.DataFrame
    demand: list[ClassDemand]
    attempted: dict[str, int]
    rejected: dict[str, int]
    seed: int
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def class_names(self) -> list[str]:
        return [c.name for c in self.config.classes]

    def summary(self) -> dict[str, Any]:
        """Key figures, JSON-serialisable."""
        sim = self.config.simulation
        dt_h = sim.dt_h
        energy = (self.load_kw[self.class_names] * dt_h).sum()
        total = self.load_kw["total_kw"]
        peak_time = total.idxmax() if len(total) else None
        per_class = {}
        for d in self.demand:
            name = d.name
            s = self.sessions[self.sessions["class"] == name]
            attempted = self.attempted.get(name, 0)
            per_class[name] = {
                "expected_ev_vehicles_per_day": round(d.ev_vehicles_per_day, 3),
                "expected_sessions_per_day": round(d.sessions_per_day, 3),
                "capacity": d.capacity,
                "mean_dwell_h": round(d.mean_dwell_h, 3),
                "sessions": len(s),
                "sessions_attempted_in_horizon": attempted,
                "sessions_rejected_in_horizon": self.rejected.get(name, 0),
                "rejection_rate": round(self.rejected.get(name, 0) / attempted, 4) if attempted else 0.0,
                "energy_kwh": round(float(energy[name]), 3),
                "peak_kw": round(float(self.load_kw[name].max()), 3),
                "load_at_system_peak_kw": round(float(self.load_kw.loc[peak_time, name]), 3)
                if peak_time is not None
                else 0.0,
                "peak_connected": int(self.occupancy[name].max()),
                "unmet_energy_kwh": round(float((s["energy_requested_kwh"] - s["energy_delivered_kwh"]).sum()), 3),
            }
        return {
            "scenario": self.config.name,
            "airport_ev_sim_version": __version__,
            "seed": self.seed,
            "start": sim.start.isoformat(),
            "days": sim.days,
            "warmup_days": sim.warmup_days,
            "resolution_min": sim.resolution_min,
            "charging_strategy": sim.charging_strategy,
            "demand_mode": self.config.demand.mode,
            "sessions": len(self.sessions),
            "peak_kw": round(float(total.max()), 3),
            "peak_time": peak_time.isoformat() if peak_time is not None else None,
            "average_kw": round(float(total.mean()), 3),
            "load_factor": round(float(total.mean() / total.max()), 4) if total.max() > 0 else 0.0,
            "energy_kwh": round(float(energy.sum()), 3),
            "classes": per_class,
        }


def run_simulation(config: Config) -> SimulationResult:
    """Run a scenario and return sessions, profiles and diagnostics.

    The run is fully determined by ``config.simulation.seed``; when it is
    ``None`` a random seed is drawn and reported in ``result.seed``.
    """
    sim = config.simulation
    seed = sim.seed if sim.seed is not None else int(np.random.SeedSequence().entropy % (2**63))

    demand = demand_table(config)
    frames: list[pd.DataFrame] = []
    attempted: dict[str, int] = {}
    rejected: dict[str, int] = {}
    for cls, d in zip(config.classes, demand):
        log.info("class %-40s %10.1f sessions/day  capacity=%s", cls.name, d.sessions_per_day, d.capacity)
        result = generate_class_sessions(config, cls, d, class_rng(seed, cls.name))
        frames.append(result.sessions)
        attempted[cls.name] = result.attempted
        rejected[cls.name] = result.rejected
        if result.rejected:
            log.warning(
                "class %s: %d of %d sessions rejected (all %s chargers busy)",
                cls.name,
                result.rejected,
                result.attempted,
                d.capacity,
            )

    non_empty = [f for f in frames if len(f)]
    sessions = pd.concat(non_empty, ignore_index=True) if non_empty else pd.DataFrame(columns=SESSION_COLUMNS)
    sessions = sessions.sort_values(["arrival_h", "session_id"], kind="stable").reset_index(drop=True)

    names = [c.name for c in config.classes]
    return SimulationResult(
        config=config,
        sessions=sessions,
        load_kw=load_profile(sessions, sim, names),
        occupancy=occupancy_profile(sessions, sim, names),
        demand=demand,
        attempted=attempted,
        rejected=rejected,
        seed=seed,
    )
